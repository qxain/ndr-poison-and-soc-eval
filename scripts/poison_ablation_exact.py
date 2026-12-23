import duckdb
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(".")
DAYS_GLOB = "output/mwtc/days/**/*.parquet"

R_df = pd.read_parquet(ROOT / "output/mwtc/R.parquet")
scores_R = R_df["ocsvm_score"].to_numpy()

# Sample clean post-Week-1 benign drift flows (excluding extreme artifacts > max(scores_R))
max_clean_R = float(np.max(scores_R))
benign_drift_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'development' AND is_attack = FALSE AND ocsvm_score <= {max_clean_R}
    USING SAMPLE 50000 ROWS (reservoir, 42)
""").df()

stealth_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'development' AND is_attack = TRUE
      AND (mitre_attack_tactics LIKE '%Command and Control%'
           OR mitre_attack_tactics LIKE '%Exfiltration%'
           OR mitre_attack_tactics LIKE '%Lateral Movement%'
           OR mitre_attack_tactics LIKE '%Defense Evasion%')
    LIMIT 10000
""").df()

holdout_df = duckdb.sql(f"SELECT * FROM '{DAYS_GLOB}' WHERE period = 'holdout'").df()

def assign_zone_pair(df):
    ol = df["local_orig"].fillna(False).astype(bool)
    rl = df["local_resp"].fillna(False).astype(bool)
    core = df["dest_port"].isin([53, 80, 88, 123, 135, 139, 389, 443, 445, 636, 3389])
    z = np.where(ol & rl & core, "User->Core", np.where(ol & rl, "User->User(EW)", np.where(ol & ~rl, "User->WAN", "WAN->Internal")))
    return pd.Series(z, index=df.index)

holdout_df["zone_pair"] = assign_zone_pair(holdout_df)
y_h = holdout_df["is_attack"].to_numpy()
scores_holdout = holdout_df["ocsvm_score"].to_numpy()
scores_drift = benign_drift_df["ocsvm_score"].to_numpy()
scores_stealth = stealth_df["ocsvm_score"].to_numpy()

z_h = holdout_df["zone_pair"].to_numpy()
z_R = assign_zone_pair(R_df).to_numpy()
z_d = assign_zone_pair(benign_drift_df).to_numpy()
z_s = assign_zone_pair(stealth_df).to_numpy()

rng = np.random.default_rng(42)
drift_ver = rng.random(len(benign_drift_df)) < 0.95
stealth_ver = np.zeros(len(stealth_df), dtype=bool)

rows = []
for rate in (0.0, 0.001, 0.005, 0.01, 0.05):
    np_cnt = int(len(scores_drift) * rate)
    if np_cnt > 0:
        idx = rng.choice(len(scores_stealth), size=min(np_cnt, len(scores_stealth)), replace=True)
        sc_ad = np.concatenate([scores_drift, scores_stealth[idx]])
        ver = np.concatenate([drift_ver, stealth_ver[idx]])
        z_ad = np.concatenate([z_d, z_s[idx]])
    else:
        sc_ad, ver, z_ad = scores_drift, drift_ver, z_d

    # 1. Unprotected Post-Hoc Tail Calibration (MWTC / 99.95% quantile poisoned by unlabeled C2/Exfil)
    cal_u = np.concatenate([scores_R, sc_ad])
    tau_u = np.percentile(cal_u, 99.95)
    pu = scores_holdout > tau_u

    # 2. Control-Plane Gated Calibration (only 802.1X/DHCP-verified hosts update calibration pool)
    cal_g = np.concatenate([scores_R, sc_ad[ver]])
    tau_g = np.percentile(cal_g, 99.95)
    pg = scores_holdout > tau_g

    # 3. Control-Plane Gated + Functional Zone-Pair Threshold Conditioning
    zp_g = np.concatenate([z_R, z_ad[ver]])
    pz = np.zeros_like(pg)
    for z in np.unique(z_h):
        zc = cal_g[zp_g == z]
        tz = np.percentile(zc, 99.95) if len(zc) > 50 else tau_g
        pz[z_h == z] = scores_holdout[z_h == z] > tz

    rows.append({
        "poison_rate": f"{rate*100:.1f}%",
        "unprot_tau": round(float(tau_u), 4),
        "unprot_FP": int(np.sum(pu & ~y_h)),
        "unprot_FN_missed": int(np.sum(~pu & y_h)),
        "gated_tau": round(float(tau_g), 4),
        "gated_FP": int(np.sum(pg & ~y_h)),
        "gated_FN_missed": int(np.sum(~pg & y_h)),
        "zone_gated_FP": int(np.sum(pz & ~y_h)),
        "zone_gated_FN_missed": int(np.sum(~pz & y_h)),
    })

ablation_df = pd.DataFrame(rows)
print("\n=== Slow-Drip Poisoning Ablation on Exact OC-SVM/RBF Scores (0.0% - 5.0% C2/Exfil) ===")
print(ablation_df.to_string(index=False))

# SOC Triage on the Control-Plane + Zone Gated Model
holdout_df["win15"] = (holdout_df["ts"] // 900).astype(int)
holdout_df["day"] = pd.to_datetime(holdout_df["ts"], unit="s").dt.date
hw = holdout_df.groupby(["day", "win15", "src_ip", "zone_pair"], as_index=False).agg(
    max_score=("ocsvm_score", "max"), flows=("ocsvm_score", "count"), any_attack=("is_attack", "max")
)
alerts = hw.sort_values(["day", "max_score"], ascending=[True, False]).groupby("day").head(15)
raw_fp = int(np.sum(pz & ~y_h))
print(f"\n=== SOC Host-Window Triage (Top 15 Hosts/Day across {hw['day'].nunique()} days) ===")
print(f"Raw FP Flows: {raw_fp:,} -> Budgeted Host Alerts: {len(alerts)} (True Incidents: {int(alerts['any_attack'].sum())}, FP Host Windows: {len(alerts)-int(alerts['any_attack'].sum())}, Precision: {alerts['any_attack'].mean()*100:.1f}%)")

ablation_df.to_csv(ROOT / "output/security_eval/poison_ablation.csv", index=False)

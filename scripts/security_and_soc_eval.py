import json, time, joblib, duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import SGDOneClassSVM

ROOT = Path(".")
preproc = joblib.load(ROOT / "artifacts/uwf-simple-29/preprocessor.joblib")
feat_meta = json.loads((ROOT / "artifacts/uwf-simple-29/features.json").read_text())
feature_cols = feat_meta["feature_columns"] if "feature_columns" in feat_meta else list(preproc.feature_names_)
DAYS_GLOB = "output/mwtc/days/**/*.parquet"

print("=== 1. Loading Preprocessor, Calibration Set (R), and Holdout (2025) ===")
R_df = pd.read_parquet(ROOT / "output/mwtc/R.parquet")
X_R = np.asarray(preproc.transform(R_df), dtype=np.float64)

stealth_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'development' AND is_attack = TRUE
      AND (mitre_attack_tactics LIKE '%Command and Control%'
           OR mitre_attack_tactics LIKE '%Exfiltration%'
           OR mitre_attack_tactics LIKE '%Lateral Movement%'
           OR mitre_attack_tactics LIKE '%Defense Evasion%')
    LIMIT 10000
""").df()

benign_drift_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'development' AND is_attack = FALSE
    USING SAMPLE 50000 ROWS (reservoir, 42)
""").df()

holdout_df = duckdb.sql(f"SELECT * FROM '{DAYS_GLOB}' WHERE period = 'holdout'").df()
print(f"Loaded R={len(R_df):,}, Stealth={len(stealth_df):,}, Drift={len(benign_drift_df):,}, 2025 Holdout={len(holdout_df):,}")

def assign_zone_pair(df):
    ol = df["local_orig"].fillna(False).astype(bool)
    rl = df["local_resp"].fillna(False).astype(bool)
    core = df["dest_port"].isin([53, 80, 88, 123, 135, 139, 389, 443, 445, 636, 3389])
    z = np.where(ol & rl & core, "User->Core", np.where(ol & rl, "User->User(EW)", np.where(ol & ~rl, "User->WAN", "WAN->Internal")))
    return pd.Series(z, index=df.index)

holdout_df["zone_pair"] = assign_zone_pair(holdout_df)
print("\n=== 2. Running End-to-End x86_64 Appliance Benchmark (1,000,000 rows) ===")
bench_raw = holdout_df.iloc[:1_000_000].copy()
t0 = time.perf_counter()
X_bench = np.asarray(preproc.transform(bench_raw), dtype=np.float64)
t_preproc = time.perf_counter() - t0

GAMMA, NU = 0.14025515, 0.002
t0 = time.perf_counter()
centers = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=4096, n_init=3).fit(X_R).cluster_centers_

def rbf_features(X, C, gamma):
    dist_sq = np.maximum(np.sum(X**2, axis=1, keepdims=True) + np.sum(C**2, axis=1, keepdims=True).T - 2.0 * (X @ C.T), 0.0)
    return np.exp(-gamma * dist_sq)

rbf_svm = SGDOneClassSVM(nu=NU, random_state=42, max_iter=1000, tol=1e-4).fit(rbf_features(X_R, centers, GAMMA))
t_fit = time.perf_counter() - t0

latency_stats = {}
for bsz in (1, 256, 4096):
    nb = min(500, len(X_bench) // bsz)
    tms = []
    for i in range(nb):
        tb = time.perf_counter()
        _ = -rbf_svm.decision_function(rbf_features(X_bench[i*bsz:(i+1)*bsz], centers, GAMMA))
        tms.append((time.perf_counter() - tb) * 1000.0)
    latency_stats[bsz] = {"p50_ms": float(np.percentile(tms, 50)), "p99_ms": float(np.percentile(tms, 99)), "flows_per_sec": float((bsz*nb)/(sum(tms)/1000.0))}

t0 = time.perf_counter()
Phi_bench = rbf_features(X_bench, centers, GAMMA)
scores_bench = -rbf_svm.decision_function(Phi_bench)
t_infer = time.perf_counter() - t0

flagged = np.where(scores_bench >= np.percentile(scores_bench, 99.0))[0]
t0 = time.perf_counter()
_ = (X_bench[flagged] - centers[np.argmax(Phi_bench[flagged], axis=1)]) ** 2
t_explain = time.perf_counter() - t0

print(f"x86_64 Preprocess (1M): {t_preproc:.2f}s ({1_000_000/t_preproc:,.0f} flows/s)")
print(f"x86_64 RBF-64 Fit (45.5k): {t_fit:.3f}s | Infer (1M): {t_infer:.3f}s ({1_000_000/t_infer:,.0f} flows/s) | Explain (10k): {t_explain*1000:.2f}ms")
for bsz, st in latency_stats.items():
    print(f"  Batch={bsz:4d} -> p50={st['p50_ms']:.3f}ms, p99={st['p99_ms']:.3f}ms, throughput={st['flows_per_sec']:,.0f} flows/s")
print("\n=== 3. Running Slow-Drip Poisoning Ablation (0.1% - 5.0% C2/Exfil) ===")
X_holdout = np.asarray(preproc.transform(holdout_df), dtype=np.float64)
X_drift = np.asarray(preproc.transform(benign_drift_df), dtype=np.float64)
X_stealth = np.asarray(preproc.transform(stealth_df), dtype=np.float64)

rng = np.random.default_rng(42)
drift_ver = rng.random(len(benign_drift_df)) < 0.95
stealth_ver = np.zeros(len(stealth_df), dtype=bool)
y_h = holdout_df["is_attack"].to_numpy()
z_h, z_R, z_d, z_s = holdout_df["zone_pair"].to_numpy(), assign_zone_pair(R_df).to_numpy(), assign_zone_pair(benign_drift_df).to_numpy(), assign_zone_pair(stealth_df).to_numpy()

rows = []
for rate in (0.0, 0.001, 0.005, 0.01, 0.05):
    np_cnt = int(len(X_drift) * rate)
    if np_cnt > 0:
        idx = rng.choice(len(X_stealth), size=min(np_cnt, len(X_stealth)), replace=True)
        X_ad, ver, z_ad = np.vstack([X_drift, X_stealth[idx]]), np.concatenate([drift_ver, stealth_ver[idx]]), np.concatenate([z_d, z_s[idx]])
    else:
        X_ad, ver, z_ad = X_drift, drift_ver, z_d

    Xp_u = np.vstack([X_R, X_ad])
    cu = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=4096, n_init=3).fit(Xp_u).cluster_centers_
    su = SGDOneClassSVM(nu=NU, random_state=42, max_iter=1000, tol=1e-4).fit(rbf_features(Xp_u, cu, GAMMA))
    tau_u = np.percentile(-su.decision_function(rbf_features(Xp_u, cu, GAMMA)), 99.95)
    pu = (-su.decision_function(rbf_features(X_holdout, cu, GAMMA))) > tau_u

    Xp_g = np.vstack([X_R, X_ad[ver]])
    cg = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=4096, n_init=3).fit(Xp_g).cluster_centers_
    sg = SGDOneClassSVM(nu=NU, random_state=42, max_iter=1000, tol=1e-4).fit(rbf_features(Xp_g, cg, GAMMA))
    cal_g = -sg.decision_function(rbf_features(Xp_g, cg, GAMMA))
    tau_g = np.percentile(cal_g, 99.95)
    sc_g = -sg.decision_function(rbf_features(X_holdout, cg, GAMMA))
    pg = sc_g > tau_g

    zp_g = np.concatenate([z_R, z_ad[ver]])
    pz = np.zeros_like(pg)
    for z in np.unique(z_h):
        zc = cal_g[zp_g == z]
        tz = np.percentile(zc, 99.95) if len(zc) > 50 else tau_g
        pz[z_h == z] = sc_g[z_h == z] > tz

    rows.append({"poison_rate": f"{rate*100:.1f}%", "unprot_tau": round(float(tau_u), 5), "unprot_FP": int(np.sum(pu & ~y_h)), "unprot_FN": int(np.sum(~pu & y_h)), "gated_FP": int(np.sum(pg & ~y_h)), "gated_FN": int(np.sum(~pg & y_h)), "zone_gated_FP": int(np.sum(pz & ~y_h)), "zone_gated_FN": int(np.sum(~pz & y_h))})

ablation_df = pd.DataFrame(rows)
print(ablation_df.to_string(index=False))

print("\n=== 4. Operational SOC Host-Window Triage (Top 15 Hosts/Day) ===")
holdout_df["rbf_score"] = sc_g
holdout_df["win15"] = (holdout_df["ts"] // 900).astype(int)
holdout_df["day"] = pd.to_datetime(holdout_df["ts"], unit="s").dt.date
hw = holdout_df.groupby(["day", "win15", "src_ip", "zone_pair"], as_index=False).agg(max_score=("rbf_score", "max"), flows=("rbf_score", "count"), any_attack=("is_attack", "max"))
alerts = hw.sort_values(["day", "max_score"], ascending=[True, False]).groupby("day").head(15)
raw_fp = int(np.sum(pg & ~y_h))
print(f"2025 Holdout Days: {hw['day'].nunique()} | Raw FP Flows: {raw_fp:,} | Budgeted Host Alerts: {len(alerts)} (True Incidents: {int(alerts['any_attack'].sum())}, FP Host Windows: {len(alerts)-int(alerts['any_attack'].sum())}, Precision: {alerts['any_attack'].mean()*100:.1f}%)")

out_dir = ROOT / "output/security_eval"
out_dir.mkdir(parents=True, exist_ok=True)
ablation_df.to_csv(out_dir / "poison_ablation.csv", index=False)
(out_dir / "summary.json").write_text(json.dumps({"x86_preproc_fps": round(1_000_000/t_preproc, 1), "x86_fit_sec": round(t_fit, 3), "x86_infer_fps": round(1_000_000/t_infer, 1), "x86_explain_10k_ms": round(t_explain*1000, 2), "latencies": latency_stats, "raw_fp_flows": raw_fp, "soc_alerts": len(alerts), "soc_true_incidents": int(alerts["any_attack"].sum())}, indent=2))
print(f"Saved results to {out_dir}")

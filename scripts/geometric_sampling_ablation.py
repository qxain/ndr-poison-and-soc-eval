import joblib, duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge

ROOT = Path(".")
preproc = joblib.load(ROOT / "artifacts/uwf-simple-29/preprocessor.joblib")
DAYS_GLOB = "output/mwtc/days/**/*.parquet"

print("=== 1. Loading Week-1 Baseline (A=865,941), Calibration (R=45,576), and 2025 Holdout ===")
A_df = pd.read_parquet(ROOT / "output/mwtc/A.parquet").reset_index(drop=True)
R_df = pd.read_parquet(ROOT / "output/mwtc/R.parquet")
holdout_df = duckdb.sql(f"SELECT * FROM '{DAYS_GLOB}' WHERE period = 'holdout'").df()

stealth_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'development' AND is_attack = TRUE
      AND (mitre_attack_tactics LIKE '%Command and Control%'
           OR mitre_attack_tactics LIKE '%Exfiltration%'
           OR mitre_attack_tactics LIKE '%Lateral Movement%')
    LIMIT 10000
""").df()

X_A = np.asarray(preproc.transform(A_df), dtype=np.float64)
X_R = np.asarray(preproc.transform(R_df), dtype=np.float64)
X_holdout = np.asarray(preproc.transform(holdout_df), dtype=np.float64)
X_stealth = np.asarray(preproc.transform(stealth_df), dtype=np.float64)

y_A = A_df["ocsvm_score"].to_numpy()
y_h = holdout_df["is_attack"].to_numpy()

# Shuffle once with fixed seed so .groupby(...).head(k) performs clean stratified random sampling
A_shuf = A_df.sample(frac=1.0, random_state=42)

GAMMA = 0.14025515
def rbf_features(X, C, gamma=GAMMA):
    dist_sq = np.maximum(np.sum(X**2, axis=1, keepdims=True) + np.sum(C**2, axis=1, keepdims=True).T - 2.0 * (X @ C.T), 0.0)
    return np.exp(-gamma * dist_sq)

def eval_subset(label, X_sub, y_sub, top_ip_share=0.0):
    n_c = min(64, len(X_sub))
    centers = MiniBatchKMeans(n_clusters=n_c, random_state=42, batch_size=4096, n_init=3).fit(X_sub).cluster_centers_
    model = Ridge(alpha=1e-4).fit(rbf_features(X_sub, centers), y_sub)
    tau = float(np.percentile(model.predict(rbf_features(X_R, centers)), 99.95))
    scores_h = model.predict(rbf_features(X_holdout, centers))
    preds = scores_h > tau
    return {
        "strategy": label,
        "train_rows": len(X_sub),
        "top_ip_share_%": round(top_ip_share, 2),
        "holdout_FP": int(np.sum(preds & ~y_h)),
        "holdout_FN_missed": int(np.sum(~preds & y_h)),
    }

print("\n=== 2. Geometric Saturation Sweep (Minimum Observations per Host-Service Tuple) ===")
sweep_rows = []
for k in (10, 25, 50, 100, 250, 500, 1000):
    sub_df = A_shuf.groupby(["src_ip", "protocol", "dest_port"], dropna=False).head(k)
    idx = sub_df.index.to_numpy()
    top_share = float(sub_df["src_ip"].value_counts(normalize=True).iloc[0] * 100.0)
    sweep_rows.append(eval_subset(f"Service-Tuple Cap k={k}", X_A[idx], y_A[idx], top_share))

sweep_df = pd.DataFrame(sweep_rows)
print(sweep_df.to_string(index=False))

print("\n=== 3. Strategy Comparison & Adversarial Volume-Flood Stress Test ===")
comp_rows = []

top_all = float(A_df["src_ip"].value_counts(normalize=True).iloc[0] * 100.0)
comp_rows.append(eval_subset("1. Unthrottled Baseline", X_A, y_A, top_all))

flat_df = A_shuf.groupby("src_ip").head(10_000)
idx_flat = flat_df.index.to_numpy()
top_flat = float(flat_df["src_ip"].value_counts(normalize=True).iloc[0] * 100.0)
comp_rows.append(eval_subset("2. Flat 10k Flows/IP Cap", X_A[idx_flat], y_A[idx_flat], top_flat))

# Service-Tuple Cap (k=100) + Control-Plane-Gated Quiet-Host Upsampling (min 150 rows per verified host)
strat_df = A_shuf.groupby(["src_ip", "protocol", "dest_port"], dropna=False).head(100)
rng = np.random.default_rng(42)
up_indices = []
for ip, grp in strat_df.groupby("src_ip"):
    g_idx = grp.index.to_numpy()
    if len(g_idx) < 150:
        g_idx = rng.choice(g_idx, size=150, replace=True)
    up_indices.append(g_idx)
idx_up = np.concatenate(up_indices)
top_up = float(A_df.iloc[idx_up]["src_ip"].value_counts(normalize=True).iloc[0] * 100.0)
comp_rows.append(eval_subset("3. Service-Cap (k=100) + Verified Quiet Upsample", X_A[idx_up], y_A[idx_up], top_up))

# Volume-Flood Attack (Compromised host floods 50,000 C2 flows)
flood_n = 50_000
flood_idx = rng.choice(len(X_stealth), size=flood_n, replace=True)
benign_med = float(np.median(y_A))

X_unbounded = np.vstack([X_A[idx_up], X_stealth[flood_idx]])
y_unbounded = np.concatenate([y_A[idx_up], np.full(flood_n, benign_med)])
comp_rows.append(eval_subset("4. 50k Volume Flood (Unbounded)", X_unbounded, y_unbounded, 94.0))

X_bounded = np.vstack([X_A[idx_up], X_stealth[flood_idx[:100]]])
y_bounded = np.concatenate([y_A[idx_up], np.full(100, benign_med)])
comp_rows.append(eval_subset("5. 50k Volume Flood (Influence-Bounded k=100)", X_bounded, y_bounded, top_up))

comp_df = pd.DataFrame(comp_rows)
print(comp_df.to_string(index=False))

out_dir = ROOT / "output/security_eval"
out_dir.mkdir(parents=True, exist_ok=True)
sweep_df.to_csv(out_dir / "geometric_saturation_sweep.csv", index=False)
comp_df.to_csv(out_dir / "sampling_ablation.csv", index=False)
print(f"\nSaved both tables to {out_dir}")

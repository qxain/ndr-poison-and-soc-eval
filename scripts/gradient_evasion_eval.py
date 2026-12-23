import json, joblib, duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge

ROOT = Path(".")
preproc = joblib.load(ROOT / "artifacts/uwf-simple-29/preprocessor.joblib")
feat_names = list(preproc.feature_names_)
DAYS_GLOB = "output/mwtc/days/**/*.parquet"

print("=== 1. Loading Baseline (A), Calibration (R), and 2025 Attack Flows ===")
A_df = pd.read_parquet(ROOT / "output/mwtc/A.parquet")
R_df = pd.read_parquet(ROOT / "output/mwtc/R.parquet")
X_A = np.asarray(preproc.transform(A_df), dtype=np.float64)
X_R = np.asarray(preproc.transform(R_df), dtype=np.float64)

tau_ocsvm = float(np.percentile(R_df["ocsvm_score"].to_numpy(), 99.95))
atk_df = duckdb.sql(f"""
    SELECT * FROM '{DAYS_GLOB}'
    WHERE period = 'holdout' AND is_attack = TRUE AND ocsvm_score > {tau_ocsvm}
    USING SAMPLE 2000 ROWS (reservoir, 42)
""").df()
X_atk = np.asarray(preproc.transform(atk_df), dtype=np.float64)

GAMMA = 0.14025515
centers = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=8192, n_init=3).fit(X_A).cluster_centers_

def rbf_features(X, C=centers, gamma=GAMMA):
    dist_sq = np.maximum(np.sum(X**2, axis=1, keepdims=True) + np.sum(C**2, axis=1, keepdims=True).T - 2.0 * (X @ C.T), 0.0)
    return np.exp(-gamma * dist_sq)

surrogate = Ridge(alpha=1e-4).fit(rbf_features(X_A), A_df["ocsvm_score"].to_numpy())
w = surrogate.coef_
b = float(surrogate.intercept_)
tau_rbf = float(np.percentile(surrogate.predict(rbf_features(X_R)), 99.95))

def rbf_score_and_grad(X):
    Phi = rbf_features(X)
    scores = Phi @ w + b
    weighted = (Phi * w[None, :]) * (-2.0 * GAMMA)
    grad = (np.sum(weighted, axis=1, keepdims=True) * X) - (weighted @ centers)
    return scores, grad

# Domain-constraint mask: discrete protocol/service/state/privacy flags are immutable
mutable_mask = np.array([
    not any(prefix in name for prefix in ("protocol_", "service_", "conn_state_", "history_", "local_orig_", "local_resp_", "is_private"))
    for name in feat_names
], dtype=np.float64)

print(f"Total features: {len(feat_names)} | Attacker-mutable continuous features: {int(mutable_mask.sum())}")

def run_pgd(X_orig, eps_l2, steps=40, step_size=0.05, constrained=True):
    X_adv = X_orig.copy()
    mask = mutable_mask if constrained else np.ones_like(mutable_mask)
    min_bounds = np.min(X_A, axis=0)
    max_bounds = np.max(X_A, axis=0)

    for _ in range(steps):
        scores, grad = rbf_score_and_grad(X_adv)
        active = (scores > tau_rbf)[:, None]
        g_masked = grad * mask[None, :]
        g_norm = np.linalg.norm(g_masked, axis=1, keepdims=True) + 1e-12
        X_adv = X_adv - active * step_size * (g_masked / g_norm)

        delta = (X_adv - X_orig) * mask[None, :]
        d_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, eps_l2 / (d_norm + 1e-12))
        X_adv = X_orig + delta * scale

        if constrained:
            X_adv = np.clip(X_adv, min_bounds, max_bounds)
    return X_adv

evasion_rows = []
for eps in (0.1, 0.25, 0.5, 1.0, 2.0):
    X_uncon = run_pgd(X_atk, eps_l2=eps, constrained=False)
    sc_uncon, _ = rbf_score_and_grad(X_uncon)
    evade_uncon = float(np.mean(sc_uncon <= tau_rbf) * 100.0)

    X_con = run_pgd(X_atk, eps_l2=eps, constrained=True)
    sc_con, _ = rbf_score_and_grad(X_con)
    evade_con = float(np.mean(sc_con <= tau_rbf) * 100.0)

    Phi_con = rbf_features(X_con)
    nearest_c = centers[np.argmax(Phi_con, axis=1)]
    max_feat_z = np.max(np.abs(X_con - nearest_c), axis=1)
    caught_by_proto = float(np.mean((sc_con <= tau_rbf) & (max_feat_z > 2.5)) * 100.0)

    evasion_rows.append({
        "L2_budget": eps,
        "unconstrained_evasion_%": round(evade_uncon, 2),
        "domain_constrained_evasion_%": round(evade_con, 2),
        "evaded_but_flagged_by_proto_residual_%": round(caught_by_proto, 2),
    })

evasion_df = pd.DataFrame(evasion_rows)
print("\n=== Domain-Constrained Gradient Evasion on 64-Unit RBFNN Surrogate ===")
print(evasion_df.to_string(index=False))

out_dir = ROOT / "output/security_eval"
out_dir.mkdir(parents=True, exist_ok=True)
evasion_df.to_csv(out_dir / "gradient_evasion.csv", index=False)
print(f"\nSaved evasion results to {out_dir / 'gradient_evasion.csv'}")

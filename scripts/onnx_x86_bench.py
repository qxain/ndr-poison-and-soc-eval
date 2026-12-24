import os, time, json, joblib, duckdb, tracemalloc
import numpy as np
import pandas as pd
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge

preproc = joblib.load("artifacts/uwf-simple-29/preprocessor.joblib")
A_df = pd.read_parquet("output/mwtc/A.parquet")
holdout_df = duckdb.sql("SELECT * FROM 'output/mwtc/days/**/*.parquet' WHERE period='holdout' LIMIT 1000000").df()

tracemalloc.start()
X_A = np.asarray(preproc.transform(A_df), dtype=np.float32)
GAMMA = 0.14025515
centers = MiniBatchKMeans(n_clusters=64, random_state=42, batch_size=8192, n_init=3).fit(X_A).cluster_centers_.astype(np.float32)

def rbf_np(X, C=centers, gamma=GAMMA):
    dist_sq = np.maximum(np.sum(X**2, axis=1, keepdims=True) + np.sum(C**2, axis=1, keepdims=True).T - 2.0 * (X @ C.T), 0.0)
    return np.exp(-gamma * dist_sq)

surrogate = Ridge(alpha=1e-4).fit(rbf_np(X_A), A_df["ocsvm_score"].to_numpy())
w = surrogate.coef_.astype(np.float32).reshape(64, 1)
b = np.array([surrogate.intercept_], dtype=np.float32)

c_norm_sq = np.sum(centers**2, axis=1, keepdims=True).T.astype(np.float32)
neg_2_centers = (-2.0 * centers.T).astype(np.float32)
neg_gamma = np.array([-GAMMA], dtype=np.float32)
zero = np.array([0.0], dtype=np.float32)

X_in = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 29])
Y_out = helper.make_tensor_value_info("score", TensorProto.FLOAT, [None, 1])

nodes = [
    helper.make_node("Mul", ["X", "X"], ["x_sq"]),
    helper.make_node("ReduceSum", ["x_sq", "axes"], ["x_norm"], keepdims=1),
    helper.make_node("MatMul", ["X", "neg_2_C"], ["cross"]),
    helper.make_node("Add", ["x_norm", "c_norm"], ["t1"]),
    helper.make_node("Add", ["t1", "cross"], ["dist_sq_raw"]),
    helper.make_node("Max", ["dist_sq_raw", "zero"], ["dist_sq"]),
    helper.make_node("Mul", ["dist_sq", "neg_gamma"], ["scaled"]),
    helper.make_node("Exp", ["scaled"], ["phi"]),
    helper.make_node("Gemm", ["phi", "W", "B"], ["score"]),
]
inits = [
    helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
    helper.make_tensor("neg_2_C", TensorProto.FLOAT, [29, 64], neg_2_centers.flatten()),
    helper.make_tensor("c_norm", TensorProto.FLOAT, [1, 64], c_norm_sq.flatten()),
    helper.make_tensor("zero", TensorProto.FLOAT, [1], zero),
    helper.make_tensor("neg_gamma", TensorProto.FLOAT, [1], neg_gamma),
    helper.make_tensor("W", TensorProto.FLOAT, [64, 1], w.flatten()),
    helper.make_tensor("B", TensorProto.FLOAT, [1], b),
]
graph = helper.make_graph(nodes, "RBF64_NDR", [X_in], [Y_out], inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx_path = "output/security_eval/rbf64.onnx"
onnx.save(model, onnx_path)

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 8
sess_opts.inter_op_num_threads = 1
ort_sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

t0 = time.perf_counter()
X_bench = np.asarray(preproc.transform(holdout_df), dtype=np.float32)
t_preproc = time.perf_counter() - t0

t0 = time.perf_counter()
scores_onnx = ort_sess.run(["score"], {"X": X_bench})[0].ravel()
t_onnx = time.perf_counter() - t0
_, peak_bytes = tracemalloc.get_traced_memory()
tracemalloc.stop()

latencies = {}
for bsz in (1, 64, 256, 2048):
    nb = min(400, len(holdout_df) // bsz)
    tms = []
    for i in range(nb):
        sl = holdout_df.iloc[i*bsz:(i+1)*bsz]
        tb = time.perf_counter()
        xb = np.asarray(preproc.transform(sl), dtype=np.float32)
        _ = ort_sess.run(["score"], {"X": xb})[0]
        tms.append((time.perf_counter() - tb) * 1000.0)
    latencies[bsz] = {
        "e2e_p50_ms": round(float(np.percentile(tms, 50)), 3),
        "e2e_p95_ms": round(float(np.percentile(tms, 95)), 3),
        "e2e_p99_ms": round(float(np.percentile(tms, 99)), 3),
        "e2e_flows_per_sec": round(float((bsz * nb) / (sum(tms) / 1000.0)), 1),
    }

res = {
    "arch": "x86_64 (ONNX Runtime C++ pinned to 8 threads)",
    "rows_benchmarked": len(holdout_df),
    "peak_heap_mb": round(peak_bytes / (1024**2), 1),
    "preprocess_1m_sec": round(t_preproc, 3),
    "preprocess_flows_per_sec": round(len(holdout_df) / t_preproc, 1),
    "onnx_rbf64_1m_sec": round(t_onnx, 4),
    "onnx_rbf64_flows_per_sec": round(len(holdout_df) / t_onnx, 1),
    "end_to_end_streaming_latencies": latencies,
}
print(json.dumps(res, indent=2))
with open("output/security_eval/onnx_x86_bench.json", "w") as f:
    json.dump(res, f, indent=2)

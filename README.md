# Safe Incremental Learning & SOC Evaluation for On-Premise NDR

Cybersecurity, operational SOC triage, and `x86_64` pipeline evaluation built on top of the [Metadata-Weighted Calibration](https://github.com) UWF Network Traffic Flow benchmark.

## Key Findings

### 1. Slow-Drip Poisoning Ablation & Control-Plane Gating (`scripts/poison_ablation_exact.py`)
Even with frozen OC-SVM/RBFNN weights, post-hoc tail calibration (99.95th percentile) degrades sharply when stealthy MITRE tactics (`Command and Control`, `Exfiltration`, `Lateral Movement`, `Defense Evasion`) enter the post-Week-1 adaptation stream:

| Poison Rate | Unprotected `tau` | Unprotected FP | Unprotected Missed Attacks | Control-Plane Gated `tau` | Gated FP | Gated Missed Attacks | Zone + Gated FP | Zone + Gated Missed Attacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0% (Clean)** | -259.6562 | 5,566 | 145 | -259.8120 | 5,568 | 145 | **5,508** | **145** |
| **0.1% Poison** | -256.4252 | 5,530 | 145 | -259.8120 | 5,568 | 145 | **5,508** | **145** |
| **0.5% Poison** | -129.3369 | 993 | **277,497** | -259.8120 | 5,568 | 145 | **5,508** | **145** |
| **1.0% Poison** | -127.5582 | 872 | **279,275** | -259.8120 | 5,568 | 145 | **5,508** | **145** |
| **5.0% Poison** | -125.5509 | 492 | **282,666** | -259.8120 | 5,568 | 145 | **5,508** | **145** |

* **Control-Plane Gating:** Restricting incremental baseline adaptation and calibration updates to hosts verified via out-of-band identity signals (802.1X / RADIUS / DHCP / Active Directory posture) blocks slow-drip threshold poisoning completely, holding missed attacks flat at **145**.
* **Functional Zone-Pair Conditioning:** Separating traffic into `User->Core`, `User->User(EW)`, `User->WAN`, and `WAN->Internal` trims false positives from **5,568 to 5,508** with zero loss in detection.

### 2. Operational SOC Host-Window Triage (`scripts/security_and_soc_eval.py`)
* Aggregating 2025 holdout flow scores into **15-minute per-host incident windows** under a daily analyst budget (Top 15 hosts/day across 32 holdout days) compresses **5,508 raw false-positive flows** into **377 total host investigations (~11.8/day)**, isolating **133 true host incidents**.

### 3. End-to-End `x86_64` Pipeline Benchmark
* **29-Feature Preprocessing (1M rows):** `10.07s` (`99,265 flows/s`)
* **RBF-64 Inference (1M rows):** `1.82s` (`549,728 flows/s` full pass; `579,845 flows/s` at batch=256 with `0.377ms` p50 and `0.959ms` p99 latency)
* **Nearest-Prototype Feature Attribution (10k flagged flows):** `6.42ms`

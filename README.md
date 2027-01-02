# ORVEXA

> **An Explainable and Calibrated Temporal AI Framework for Multi-Horizon Spacecraft Conjunction-Risk Prioritization**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3+-61DAFB.svg?logo=react&logoColor=black)](https://reactjs.org/)
[![Vite](https://img.shields.io/badge/Vite-6.2+-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7+-3178C6.svg?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Source tests: 18 passed](https://img.shields.io/badge/Source_tests-18_passed-brightgreen.svg)](tests/)
[![Data: ESA Challenge](https://img.shields.io/badge/Dataset-ESA%20Kelvins%20CDMs-blue.svg)](https://kelvins.esa.int/collision-avoidance-challenge/)

---

## 1. Overview

**ORVEXA – Intelligent Space Debris Trajectory and Risk Assessment System**

Roshini S · Harevasu S · Sreevatsan

Department of Artificial Intelligence and Machine Learning, Saveetha Engineering College

**ORVEXA** is a research decision-support prototype that evaluates whether deep causal sequence modeling and distribution-free conformal uncertainty quantification improve event-level spacecraft conjunction-risk prioritization over physics-derived estimates, snapshot tabular models, and temporal-summary XGBoost baselines using historical European Space Agency (ESA) Conjunction Data Messages (CDMs).

Spacecraft conjunction assessment is intrinsically sequential: as the Time of Closest Approach (TCA) approaches, tracking radars and optical sensors acquire new observations, updating orbit ephemerides and covariance ellipses. ORVEXA models these evolving conjunction time series using **Masked Causal Temporal Convolutional Networks (TCNs)** and **Conformalized Quantile Regression (CQR)** across multiple operational warning horizons ($H2$, $H3$, $H5$, and $H6$).

```
                                      ORVEXA Pipeline Architecture
 ┌─────────────────┐      ┌─────────────────────────┐      ┌───────────────────────────┐      ┌─────────────────────────┐
 │ Historical CDMs │ ───► │  Horizon Prefix Filter  │ ───► │  Masked Causal TCN (M4)   │ ───► │  Conformal Quantile     │
 │ (162k rows,     │      │  (Strict t >= H cutoff; │      │  - Dilated Causal Conv1D  │      │  Regression (CQR)       │
 │  13.1k events)  │      │   Zero future leakage)  │      │  - Non-crossing Quantiles │      │  - 90% Coverage Target  │
 └─────────────────┘      └─────────────────────────┘      └───────────────────────────┘      └─────────────────────────┘
                                                                                                           │
                                                                                                           ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐   ┌─────────────────────────┐
 │                       ORVEXA Demonstration Web Platform                                │   │ Calibrated Triage Alert │
 │  - React + TypeScript + Vite Space Situational Awareness (SSA) Control Dashboard       │◄──│  - Point Estimate (q50) │
 │  - FastAPI Read-Only Inference Engine Backed by Frozen Candidate C Artifacts           │   │  - Adaptive [q05, q95]  │
 └────────────────────────────────────────────────────────────────────────────────────────┘   │  - Ranked Alert Queue   │
                                                                                              └─────────────────────────┘
```

> [!IMPORTANT]
> **Operational Safety Disclaimer:**<br>
> **Research estimate only. ORVEXA is not an operational collision-avoidance authority.**<br>
> ORVEXA does not control spacecraft, plan maneuvers, perform debris removal, or certify collision probabilities.

---

## 2. Key Scientific Findings & Benchmark Results

The tables below reproduce the [team’s original benchmarks](https://github.com/Harevasu/orvexa/tree/64a62fb104dd8c7e292bde67c0a4ec8db6c22ca1). The historical ranking experiment and the Phase 5 interval experiment used **different models and different test events**. A review budget limits how many alerts an analyst reads. Interval coverage measures how often an interval contains the final reported risk. One does not imply the other.

### 2.1 Performance by warning horizon

1. **H2 · 48 hours.** The first 89 alerts out of 1,799 contained 9 of the 10 high-risk encounters in the historical test. A repeat run found 7 of 10.
2. **H3 and H5 · 72 and 120 hours.** Reviewing the first 10% of alerts recovered 5 of 8 high-risk encounters at H3, but only 1 of 7 at H5. H5 point accuracy also varied between training runs.
3. **H6 · 144 hours.** Point prediction had negative $R^2$ on both test sets. The calibrated interval covered 90.20% of the internal test targets, but only three of those targets met the high-risk threshold.

### 2.2 Historical Benchmark (Phase 3B & Phase 4A)

Evaluated on the **Historical Master Test Partition** ($N = 1,974$ events, indices $[11180, 13153]$) using deterministic candidate model $M_4$ (37 channels: One-Hot Categoricals + $\log_{10}$ Covariances):

| Horizon ($H$) | Lead Time | Qualifying Events ($N$) | MAE | RMSE | $R^2$ | Pearson $r$ | Spearman $\rho$ | Critical Events ($y \ge -5.0$) | Recall @ 5% Budget | Recall @ 10% Budget | Precision @ 10% Budget |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$H2$** | 48.0h (2.0d) | 1,799 | **3.3257** | **6.7579** | **+0.5163** | 0.7475 | 0.6772 | 10 | **90.0%** (9/10) | **90.0%** (9/10) | 5.03% (9/179) |
| **$H3$** | 72.0h (3.0d) | 1,700 | **3.9943** | **7.6320** | **+0.3876** | 0.6760 | 0.6430 | 8 | **37.5%** (3/8) | **62.5%** (5/8) | 2.94% (5/170) |
| **$H5$** | 120.0h (5.0d) | 1,437 | **5.1215** | **8.9892** | **+0.1413** | 0.5198 | 0.5012 | 7 | **14.3%** (1/7) | **14.3%** (1/7) | 0.70% (1/143) |
| **$H6$** | 144.0h (6.0d) | 1,279 | **5.6799** | **9.6195** | **-0.0162** | 0.4149 | 0.4022 | 6 | **0.0%** (0/6) | **16.7%** (1/6) | 0.79% (1/127) |

---

### 2.3 Phase 5 Probabilistic Benchmark (Quantile M4 + CQR)

Evaluated on the independent **Phase 5 Internal Test Partition** ($N = 1,677$ events, indices $[9503, 11179]$) with 95% bootstrap confidence intervals (1,000 resamples):

| Horizon ($H$) | Lead Time | Test Samples ($N$) | Point Pred $\hat{q}_{0.50}$ MAE | Point Pred $\hat{q}_{0.50}$ $R^2$ [95% CI] | Spearman $\rho$ | Mean Pinball Loss | CQR 90% Empirical Coverage | CQR Mean Interval Width | CQR Tail Coverage ($y \ge -5.0$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$H2$** | 48.0h (2.0d) | 1,528 | **3.3418** | **+0.5850** [0.535, 0.639] | **0.7188** | 0.9869 | **92.15%** | **12.54** | 75.0% (3/4) |
| **$H3$** | 72.0h (3.0d) | 1,429 | **3.7289** | **+0.4842** [0.425, 0.546] | **0.6802** | 1.1688 | **92.58%** | **17.95** | 66.7% (2/3) |
| **$H5$** | 120.0h (5.0d) | 1,193 | **5.3404** | **+0.1897** [0.124, 0.260] | **0.5228** | 1.4805 | **92.96%** | **20.83** | **100.0%** (3/3) |
| **$H6$** | 144.0h (6.0d) | 1,071 | **5.9731** | **-0.1665** [-0.245, -0.087] | **0.3785** | 1.5580 | **90.20%** | **18.03** | **100.0%** (3/3) |

> [!NOTE]
> - **Zero Crossing Violations:** Quantile heads guarantee strict monotonicity ($\hat{q}_{0.05} < \hat{q}_{0.50} < \hat{q}_{0.95}$) via non-negative softplus increments ($0.000000$ crossing rate across all validation sequences).
> - **Adaptive Sharpness:** Conformalized Quantile Regression (CQR) reduces uncertainty interval widths by **47.1% to 52.5%** relative to standard constant-width residual conformal prediction.

---

## 3. Methodological Architecture

### 3.1 Event partitions and warning cutoffs

To prevent data contamination and temporal lookahead bias, ORVEXA enforces strict event-level chronological partitioning and prefix filtering:

```
Total Conjunction Event Pool (13,154 Unique Events)
  ├── Eligible Phase 5 Events (11,180 Events / 85.0%)
  │     ├── Phase 5 Train:        6,708 Events (60.0%) [Indices 0 to 6707]      ──► Normalizer fitting & model training ONLY
  │     ├── Phase 5 Validation:   1,677 Events (15.0%) [Indices 6708 to 8384]   ──► Early stopping & candidate audit ONLY
  │     ├── Phase 5 Calibration:  1,118 Events (10.0%) [Indices 8385 to 9502]   ──► Conformal quantile calibration ONLY
  │     └── Phase 5 Internal Test:1,677 Events (15.0%) [Indices 9503 to 11179]  ──► Blind final evaluation ONLY
  │
  └── Historical Master Test (1,974 Events / 15.0%)    [Indices 11180 to 13153] ──► PERMANENTLY QUARANTINED
```

- **Horizon Cutoff Adherence:** At warning horizon $H$, all CDM records with $\text{time\_to\_tca} < H$ are excluded.
- **Train-Only Preprocessing:** The preprocessor learns scaling statistics from training observations only and reuses them for validation, calibration and testing.
- **Sequence Contract:** Time series are left-padded to sequence length $L=23$ with validity masks ($1 = \text{valid}$, $0 = \text{padding}$). Pooling extracts representations strictly from the final valid timestep.

### 3.2 Model Families

1. **Physics Baselines:** `max_risk_estimate` (ESA CDMs maximum operational risk proxy) and `max_risk_scaling`.
2. **Tabular Baselines:** Ridge Regression, Snapshot XGBoost (most recent permissible CDM), and Temporal-Summary XGBoost (mean, std, min, max, delta over the CDM sequence).
3. **Deterministic Causal TCN ($M_0 \to M_5$):** Multi-layer causal 1D dilated convolutions with receptive field covering full CDM histories, Huber loss ($\delta=1.0$), AdamW optimizer, and learning-rate reduction on a validation plateau.
4. **Quantile Causal TCN + CQR:** Multi-quantile pinball loss for $q \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$ with non-crossing parameterization:


   The network predicts the lowest quantile first. Each subsequent output adds a positive step to its predecessor:

   $$\hat{q}_{k}(x) = \hat{q}_{k-1}(x) + \operatorname{softplus}(f_{k}(x)) + \epsilon$$

   Split conformalized quantile regression targets 90% marginal coverage under exchangeability. Coverage for individual events or rare subgroups is not guaranteed.

---

## 4. Repository Layout

```text
orvexa/
├── README.md                           # Master project documentation (this file)
├── pyproject.toml                     # Python package specifications and dependencies
├── requirements-lock.txt              # Frozen, reproducible dependency tree
├── rules.md                           # Context and engineering invariants
├── ORVEXA_TESTING.md                  # Verification suite protocol
│
├── backend/                           # FastAPI read-only inference backend
│   ├── main.py                        # API routes, CORS middleware, startup audit
│   ├── schemas.py                     # Pydantic data schemas
│   ├── inference.py                   # Read-only Candidate C inference dispatcher
│   ├── data_service.py                # Safe non-sealed demo event loader & catalog
│   ├── benchmarks_service.py          # Scientific benchmark data service
│   └── orbital_service.py             # Auxiliary SGP4 orbit ephemeris engine
│
├── frontend/                          # Space Situational Awareness React frontend
│   ├── package.json                   # NPM configuration & dependencies
│   ├── vite.config.ts                 # Vite bundler configuration & backend proxy
│   ├── tailwind.config.js             # Aerospace dark theme styling
│   └── src/
│       ├── App.tsx                    # Main layout and tab state manager
│       ├── components/                # Header, Sidebar, MetricCard, QuantileChart
│       ├── pages/                     # 8 dedicated demonstration views
│       ├── services/api.ts            # Typed HTTP API client
│       └── types/api.ts               # TypeScript data interfaces
│
├── configs/                           # Experiment and pipeline configurations
│   ├── base.yaml                      # Global configuration
│   ├── features.yaml                  # Feature registry and group whitelists
│   ├── horizons.yaml                  # Warning horizon cutoffs (H2, H3, H5, H6)
│   ├── models.yaml                    # Model hyperparameter specifications
│   └── phase3b_experiments.json       # Feature intervention configurations (M0-M5)
│
├── data/                              # Data storage (Git-ignored raw assets)
│   ├── README.md                      # Data handling rules & integrity guidelines
│   ├── raw/esa/                       # Original ESA train_data.csv (immutable)
│   ├── processed/                     # Leakage-free event views, sequences, snapshots
│   └── manifests/                     # Checksum manifests and schema reports
│
├── src/orvexa/                        # Core Python package
│   ├── models_tcn.py                  # Masked causal TCN architecture
│   ├── models_probabilistic.py        # Non-crossing Quantile TCN architecture
│   ├── conformal.py                   # Split conformal & CQR calibrators
│   ├── losses_quantile.py             # Multi-quantile pinball loss functions
│   ├── preprocessing_phase3b.py       # Advanced M4 transform preprocessor
│   ├── regression_metrics.py          # MAE, RMSE, Pearson r, Spearman rho, R²
│   ├── ranking_metrics.py             # Recall@K, Precision@K, NDCG@K
│   ├── bootstrap.py                   # Event-level bootstrap confidence intervals
│   └── orbit/                         # Auxiliary SGP4 TLE/OMM propagation module
│
├── scripts/                           # Reproducible pipeline execution scripts
├── tests/                             # Unit tests and artifact-dependent checks
├── artifacts/                         # Split manifests; models and calibrators generated locally
├── reports/                           # Formal scientific audits and benchmark reports
├── docs/                              # Architecture, PRD, and technical specifications
├── scratch/                           # Research audits and exploratory scripts
└── app/                               # Auxiliary Streamlit research dashboard
```

---

## 5. Quickstart & Demonstration Guide

### 5.1 Environment Setup

ORVEXA requires **Python 3.11+** and **Node.js 18+**.

```bash
# 1. Clone the repository
git clone https://github.com/Roshini2201/orvexa.git
cd orvexa

# 2. Create and activate a Python virtual environment
python -m venv .venv-orvexa
source .venv-orvexa/bin/activate       # On Linux / macOS
# .venv-orvexa\Scripts\activate        # On Windows (PowerShell / CMD)

# 3. Install Python package and dependencies
pip install -e ".[dev]"
pip install fastapi uvicorn httpx
```

---

> [!NOTE]
> **Prepare the data and models before launching the dashboard.** The source includes the split manifests, not the ESA dataset or trained checkpoints. Download the [ESA challenge dataset](https://doi.org/10.5281/zenodo.4463683), extract the training archive and place `train_data.csv` in `data/raw/esa/`. From the project root, run steps **7–9** in Section 5.4 to train, calibrate and evaluate the models. These steps generate the artifacts used by the API and can take considerable time on a CPU.

### 5.2 Running the Web Demonstration Platform

The primary ORVEXA demonstration platform consists of a **FastAPI backend** (running real-time inference on frozen Candidate C weights) paired with a modern **React + Vite + TypeScript frontend**:

#### Terminal 1: Launch FastAPI Backend
```powershell
.venv-orvexa\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Terminal 2: Launch React Frontend
```powershell
cd frontend
npm ci
npm run dev
```

Open your browser at: **`http://localhost:5173`**

```
┌────────────────────────────────────────────────────────────────────────┐
│                        ORVEXA Web Demonstration Modules                │
├────────────────────────────┬───────────────────────────────────────────┤
│ 1. Conjunction Risk        │ Interactive workbench: select event &     │
│    Analysis (Main)         │ horizon, click "Analyze Conjunction",     │
│                            │ view median q50 & 90% CQR uncertainty.   │
├────────────────────────────┼───────────────────────────────────────────┤
│ 2. Event Detail & CDMs     │ Chronological CDM approach sequence,      │
│                            │ miss distance & Mahalanobis evolution.    │
├────────────────────────────┼───────────────────────────────────────────┤
│ 3. Horizon Comparison      │ Side-by-side sweep across H2, H3, H5, H6  │
│                            │ with point R² vs CQR coverage trade-off.  │
├────────────────────────────┼───────────────────────────────────────────┤
│ 4. Ranked Alerts Queue     │ Prioritized triage queue sorted by risk   │
│                            │ with one-click workbench loading.         │
├────────────────────────────┼───────────────────────────────────────────┤
│ 5. Reliability Audit       │ Empirical coverage verification on 1,677  │
│                            │ test events (90.20% - 92.96% coverage).   │
├────────────────────────────┼───────────────────────────────────────────┤
│ 6. Robustness & Limits     │ Unmasked H6 negative R² (-0.16651) and    │
│                            │ scientific explanation of uncertainty.   │
├────────────────────────────┼───────────────────────────────────────────┤
│ 7. Scientific Glossary     │ Technical guide to CDMs, TCA, log10(Pc),  │
│                            │ Causal TCNs, Pinball loss, and CQR.       │
├────────────────────────────┼───────────────────────────────────────────┤
│ 8. Auxiliary Ephemeris     │ SGP4 orbit propagation visualizer         │
│                            │ decoupled from ML risk scoring.           │
└────────────────────────────┴───────────────────────────────────────────┘
```

---

### 5.3 Running the Test Suite

The following 18 source-only checks passed without trained models or the full dataset:

```bash
python -m pytest tests/test_horizon_filtering.py tests/test_split_leakage.py tests/test_metrics.py tests/test_tcn_shapes.py
```

For the full research environment:

```bash
# Run full test suite (158 tests)
pytest -v

# Run backend API integration tests only
pytest tests/test_backend_api.py -v

# Run frontend production build & TypeScript typecheck
cd frontend
npm run build
```

Some full-suite checks require archived experiment outputs or compare against fixed benchmark values. Regenerated models can produce different results.

---

### 5.4 End-to-End Pipeline Reproduction

To reproduce the multi-phase experimental benchmarks from scratch:

```bash
# 1. Audit raw ESA dataset and generate schema report
python scripts/audit_data.py

# 2. Construct horizon-filtered event views and sequence tensors (H2, H3, H5, H6)
python scripts/build_event_dataset.py
python scripts/build_h6_dataset.py

# 3. Train and evaluate Phase 1 tabular baselines
python scripts/run_phase1_baselines.py

# 4. Train and evaluate Phase 2B causal TCN sequence models
python scripts/run_phase2b_temporal.py

# 5. Execute Phase 3B feature intervention study (M0 through M5)
python scripts/run_phase3b_combined_experiments.py

# 6. Train and evaluate Phase 4A 6-day horizon extension (H6)
python scripts/run_phase4a_step2_training.py

# 7. Train Phase 5 Quantile M4 TCN models (H2, H3, H5, H6)
python scripts/run_phase5_step3_probabilistic_training.py

# 8. Fit CQR Conformal Calibrators and audit validation set
python scripts/run_phase5_step4_audit.py

# 9. Evaluate blind Phase 5 Internal Test set
python scripts/run_phase5_step5_blind_internal_test.py

# 10. Execute final scientific audit and cross-phase reconciliation
python scripts/run_phase5_step6_final_scientific_audit.py
```

---

## 6. Scientific Documentation & Audit Trail

These links point to the design documents and experiment code included in this repository:

| Phase | Milestone / Document | Focus Area |
| :---: | :--- | :--- |
| **Design** | [`docs/ORVEXA_PRD.md`](docs/ORVEXA_PRD.md) | Product Requirements Document |
| **Design** | [`docs/ORVEXA_TECHNICAL_DESIGN.md`](docs/ORVEXA_TECHNICAL_DESIGN.md) | Technical Architecture & Equations |
| **Phase 2A** | [`tests/test_phase2a_temporal_audit.py`](tests/test_phase2a_temporal_audit.py) | Temporal Leakage Audit & Protocol Freeze |
| **Phase 2B** | [`scripts/run_phase2b_temporal.py`](scripts/run_phase2b_temporal.py) | Causal TCN Sequential Modeling Benchmark |
| **Phase 3A** | [`scripts/run_phase3a_diagnostics.py`](scripts/run_phase3a_diagnostics.py) | Diagnostic Failure Mode & Tail Analysis |
| **Phase 3B** | [`scripts/run_phase3b_blind_test_evaluation.py`](scripts/run_phase3b_blind_test_evaluation.py) | Feature Intervention Study & Blind Test ($M_0 \to M_5$) |
| **Phase 4A** | [`scripts/run_phase4a_step4_blind_test.py`](scripts/run_phase4a_step4_blind_test.py) | Six-day horizon evaluation ($H6$) |
| **Phase 5** | [`scripts/run_phase5_step6_final_scientific_audit.py`](scripts/run_phase5_step6_final_scientific_audit.py) | Quantile TCNs, Conformal Prediction (CQR), & Final Reconciliation |

---

## 7. Citation & Acknowledgments

If you use ORVEXA in your academic research or space situational awareness benchmarking, please cite:

```bibtex
@misc{orvexa2026,
  author = {ORVEXA Project Team},
  title = {ORVEXA: An Explainable and Calibrated Temporal AI Framework for Multi-Horizon Spacecraft Conjunction-Risk Prioritization},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Roshini2201/orvexa}},
  note = {Research Decision-Support Prototype}
}
```

### Acknowledgments & Data Sources
- **Project source:** Adapted from [Harevasu/orvexa](https://github.com/Harevasu/orvexa/tree/64a62fb104dd8c7e292bde67c0a4ec8db6c22ca1) under the MIT licence. This version preserves integer event IDs between the alert queue and the inference API and uses project-relative paths for the research scripts.
- **European Space Agency (ESA):** Space Debris Office and the Kelvins Collision Avoidance Challenge dataset.
- **Space-Track & CelesTrak:** Auxiliary orbital mechanics and TLE reference ephemerides.
- **PyTorch-TCN, FastAPI, React & scikit-learn:** Core sequence modeling, API, and frontend presentation frameworks.

---

## 8. License

This project is licensed under the [MIT License](LICENSE).

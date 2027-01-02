# orvexa
ORVEXA - Intelligent Space Debris Trajectory and Risk Assessment System

ORVEXA ranks close approaches between spacecraft and other orbiting objects. Given the updates available two, three, five or six days before closest approach, it estimates the final reported collision risk and shows a calibrated prediction interval. A separate orbit viewer displays example trajectories.

**Research use only.** The forecast target is the final risk estimate in an ESA Conjunction Data Message, not an observed collision. ORVEXA does not control spacecraft or recommend manoeuvres.

## Project team

Roshini S · Harevasu S · Sreevatsan

Department of Artificial Intelligence and Machine Learning, Saveetha Engineering College

This project is based on the [ORVEXA team repository](https://github.com/Harevasu/orvexa/tree/64a62fb104dd8c7e292bde67c0a4ec8db6c22ca1), under the [MIT licence](LICENSE). This copy includes the local fix that keeps integer event IDs consistent between the ranked alert queue and the inference API.

## Repository guide

| Folder | Contents |
| --- | --- |
| [src/orvexa](src/orvexa) | CDM preprocessing, temporal convolutional networks, quantile regression, interval calibration and orbit propagation |
| [scripts](scripts) | Data preparation, training and evaluation |
| [artifacts/splits](artifacts/splits) | Event-level partitions for the experiments |
| [backend](backend) | FastAPI service for the research dashboard |
| [frontend](frontend) | React and TypeScript interface with eight views |
| [tests](tests) | Unit and integration tests |

## Local setup

Use Python 3.11 and Node.js 20. From a terminal in which your Python virtual environment is active:

```sh
git clone https://github.com/Roshini2201/orvexa.git
cd orvexa
python -m pip install -e ".[dev]" fastapi uvicorn httpx
cd frontend
npm ci
npm run build
cd ..
```

### Prepare the data and models

This is a source distribution. It excludes downloaded datasets, trained weights, generated predictions and installed packages. The dashboard backend needs the local data and generated artifacts before it can start.

1. Download the [ESA Collision Avoidance Challenge dataset](https://doi.org/10.5281/zenodo.4463683). Extract the competition training archive and place `train_data.csv` in `data/raw/esa/`. The public training file contains 162,634 messages for 13,154 events.
2. From the project root, run the following in order. Training can take considerable time on a CPU. Use a fresh working directory for a new experiment; these scripts write model and evaluation files. Keep the checked-in partitions unchanged.

```sh
python scripts/run_phase5_step3_probabilistic_training.py
python scripts/run_phase5_step4_audit.py
python scripts/run_phase5_step5_blind_internal_test.py
```

### Launch the dashboard

Start the API from the project root:

```sh
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the same project root:

```sh
cd frontend
npm run dev -- --host 127.0.0.1
```

Visit [the local dashboard](http://127.0.0.1:5173). For a worked example, search for event **7134**, select **H2** and choose **Analyze Conjunction**. Inspect the CDM history to see which observations preceded the 48-hour cutoff.

## Testing and interpretation

To run a small group of checks without the full dataset or model checkpoints:

```sh
python -m pytest tests/test_horizon_filtering.py tests/test_split_leakage.py tests/test_metrics.py tests/test_tcn_shapes.py
```

Some full-suite tests require earlier experiment outputs that are not distributed here. Others compare against specific benchmark values. A new training run can produce different metrics. Consult the [team’s recorded benchmarks](https://github.com/Harevasu/orvexa/blob/64a62fb104dd8c7e292bde67c0a4ec8db6c22ca1/README.md) for the original experiments. The historical point-model test and the internal quantile-model test use different events. Overall interval coverage does not establish recall for rare high-risk encounters.

## Data credit

T. Uriot, D. Izzo, J. Martinez-Heras, F. Letizia and J. Siminski, [Collision Avoidance Challenge dataset](https://zenodo.org/records/4463683), Zenodo, 2021. The dataset is distributed separately under its own licence.

# Battery State-of-Health & Remaining-Life Dashboard

Predicts the **State of Health (SOH)** of lithium-ion batteries from a single discharge cycle, estimates **remaining useful life (RUL)**, and shows everything in an interactive Streamlit dashboard. Containerised with Docker and deployed on AWS EC2.

![App Dashboard Screenshot](assets/dashboard_preview.png)
[View Project Documentation (PDF)](assets/dashboard_soh.pdf)
## What it does

- **SOH %** on a colour-coded gauge, with a status label (Healthy / Degrading / Replace now)
- **Remaining useful life** in cycles, with a range, based on a configurable end-of-life threshold (default 70%)
- **SOH trend chart** with the forecast to end of life and, when the file has it, the measured SOH
- **Temperature chart** with a configurable warning limit
- **Discharge-curve viewer** for any cycle, compared with the first cycle
- **Replay mode:** view the battery as it was at an earlier cycle and compare the forecast with what happened next
- **Upload your own CSV** (one cycle or a whole battery) or pick a sample battery
- **Accuracy panel** showing the cross-validation results

## Data

NASA Prognostics Center of Excellence (PCoE) lithium-ion battery ageing dataset. 7 cells, 268,257 discharge records, 913 cycles after cleaning.

| Group | Cells | Conditions |
|---|---|---|
| Room temperature | B05, B07 | about 24 °C, 2 A discharge |
| High load | B33, B34 | 4 A discharge, temperature up to about 61 °C |
| Cold | B46, B47, B48 | about 4 °C, 1 A discharge |

SOH is defined as measured capacity divided by the 2.0 Ah rated capacity.
Raw data is not included in this repository. <!-- Add the dataset link here -->

## Method

1. **Ingestion:** read each battery file and tag it with a `battery_id`.
2. **Cleaning:** drop cycles with failed capacity measurements (for example SOH = 0, or sudden dips far from neighbouring cycles) and the unreliable first cycles of B33 and B34.
3. **Feature extraction:** turn the thousands of rows of each discharge cycle into one row of 8 features:
   internal-resistance proxy, time spent in two partial voltage windows (4.0 to 3.7 V, 3.7 to 3.5 V), voltage at 600 s and 1200 s, mean temperature, temperature rise, and mean current.
4. **Training and validation:** leave-one-battery-out cross-validation across Ridge, Random Forest and Gradient Boosting; the best model is retrained on all batteries.
5. **RUL:** straight-line trends fitted to the recent predicted SOH (last 20, 40 and 80 cycles) and extended to the end-of-life threshold. The middle fit is the estimate and the spread gives the range.

### Avoiding label leakage

Capacity is SOH multiplied by a constant, so any feature that is effectively capacity makes the task trivial. The first version of this project took capacity as an input and used a random row-level split, which put near-identical cycles of the same battery in both train and test sets. This version removes capacity, avoids full-discharge integrals (total duration, ampere-hours, energy), and validates by whole battery.

## Results

Leave-one-battery-out, each battery predicted by a model that never saw it. Error is in SOH fraction (0.025 = 2.5 percentage points).

| Model | Mean MAE | Mean R² |
|---|---|---|
| **Random Forest** | **0.025** | **0.72** |
| Gradient Boosting | 0.027 | 0.69 |
| Ridge (baseline) | 0.038 | 0.29 |

Random Forest per held-out battery:

| Battery | MAE | R² |
|---|---|---|
| B05 | 0.043 | 0.53 |
| B07 | 0.030 | 0.75 |
| B33 | 0.009 | 0.95 |
| B34 | 0.012 | 0.82 |
| B46 | 0.030 | 0.59 |
| B47 | 0.025 | 0.77 |
| B48 | 0.024 | 0.64 |

<!-- Check these against artifacts/lobo_results.csv after you train, and update if they differ. -->

## Project structure

```
src/
  components/
    data_ingestion.py        # read battery files, add battery_id
    data_transformation.py   # cleaning + cycle-level features
    model_trainer.py         # leave-one-battery-out, model selection, save model
    rul.py                   # remaining-life estimate and status
  pipeline/
    train_pipeline.py        # runs ingestion -> transformation -> training
    predict_pipeline.py      # loads the model and predicts from a discharge CSV
  utils.py
dashboard.py                 # Streamlit app
Dockerfile
```

## Run it

```bash
pip install -r requirements.txt

# 1. Put the battery files in Dataset/  (named like B05_discharge_soh.csv)
# 2. Train
python -m src.pipeline.train_pipeline

# 3. Start the dashboard
streamlit run dashboard.py
```

### Input format for uploads

A CSV with columns `terminal_voltage, terminal_current, temperature, time`, and optionally `cycle`. One cycle gives an SOH; several cycles also give a trend and a remaining-life estimate (at least 10 cycles).

### Docker

```bash
docker build -t soh-dashboard .
docker run -p 8501:8501 soh-dashboard      # http://localhost:8501
```

## Deployment

Deployed as a Docker container on an AWS EC2 instance (Amazon Linux 2023, t3.small), with the security group allowing HTTP from the internet and SSH only from my IP. The instance has since been shut down to avoid ongoing cost, so there is no live link; see the screenshots above.

## Limitations

- **Small, lab-controlled data:** 7 cells from one dataset and one chemistry. Results should not be assumed to carry over to other cells or real-world driving profiles.
- **Unseen operating conditions are untested.** The model is validated on new batteries, but each held-out battery has siblings with similar conditions in the training set. It may do much worse on a temperature or load it has never seen.
- **RUL is a simple trend extrapolation,** not a trained model. Early in a battery's life the forecast is rough and the range is wide, and it has only been checked informally against measured data.
- **Noisy labels:** some SOH labels in the source data are measurement failures. They were removed with a rule-based filter, which could miss or remove genuine cycles.
- **The demo app has no login and no HTTPS.**

## Possible next steps

- Add other public datasets (for example CALCE or Oxford) and test on a different lab's cells
- Validate across operating conditions (hold out an entire temperature group)
- Train a dedicated RUL model with prediction intervals
- Add HTTPS and authentication, and automated tests/CI

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, Plotly, Docker, AWS EC2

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

## Method

1. **Ingestion:** read each battery file and tag it with a `battery_id`.
2. **Cleaning:** drop cycles with failed capacity measurements (for example SOH = 0, or sudden dips far from neighbouring cycles) and the unreliable first cycles of B33 and B34.
3. **Feature extraction:** turn the thousands of rows of each discharge cycle into one row of 8 features:
   internal-resistance proxy, time spent in two partial voltage windows (4.0 to 3.7 V, 3.7 to 3.5 V), voltage at 600 s and 1200 s, mean temperature, temperature rise, and mean current.
4. **Training and validation:** leave-one-battery-out cross-validation across Ridge, Random Forest and Gradient Boosting; the best model is retrained on all batteries.
5. **RUL:** straight-line trends fitted to the recent predicted SOH (last 20, 40 and 80 cycles) and extended to the end-of-life threshold. The middle fit is the estimate and the spread gives the range.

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


## Run it

```bash
pip install -r requirements.txt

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


## Tech stack
Python, pandas, NumPy, scikit-learn, Streamlit, Plotly, Docker, AWS EC2

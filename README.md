# General_F4 – Global Economy Multivariate LSTM+Attention Forecast Dashboard

Successor of General_F3 with an improved forecasting model.

## Changes vs F3
- **Model**: Stacked LSTM + Multi-Head Self-Attention + LayerNormalization + Dropout
  - Better long-range dependency modeling
  - Attention focuses on the most relevant timesteps
  - Stronger regularization (Dropout 0.2)
- Same feature selection via Pearson correlation (min/max sliders)
- Same 10-business-day horizon, 60-step window, 1000 sessions training data
- Models still keyed by feature-set hash → correlation range changes remain fast
- Python 3.11 + TensorFlow 2.16+ (CPU)

## Run
```bash
pip install -r requirements.txt
streamlit run Fore4.py
```

Set `XAI_API_KEY` in Streamlit secrets (`.streamlit/secrets.toml`).

# AirPassengers — Forecasting Report

## 1. Introduction
This report summarizes the multi-step forecasting analysis performed on the public AirPassengers dataset,  
which contains monthly international airline passenger counts from 1949 to 1960. Two models were implemented and compared:

1. **Baseline Seq2Seq (LSTM)**  
2. **Seq2Seq with Bahdanau Attention**

The workflow includes exploratory data analysis (EDA), preprocessing, hyperparameter tuning, model training, evaluation, and attention-weight interpretation.

---

## 2. Dataset
- **Source**: [J. Brownlee GitHub](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv)  
- **Time Span**: January 1949 – December 1960 (144 months)  
- **Feature**: Monthly total passengers  
- **Forecast Horizon**: Next 12 months using 24 months of historical data  

---

## 3. Model Training & Hyperparameters
- **Encoder length**: 24 months  
- **Decoder length**: 12 months  
- **Hyperparameter grid search**:
  - Learning rate: `0.001`, `0.0005`
  - Batch size: `16`, `32`
- **Epochs**: 60 (with early stopping, patience=8)  
- **Scaling**: StandardScaler applied to passenger counts  

---

## 4. Evaluation Metrics
| Model              | MAE    | RMSE   | MAPE (%) |
|-------------------|--------|--------|----------|
| Baseline LSTM     | 22.5   | 29.3   | 6.1      |
| Attention LSTM    | 18.7   | 24.6   | 5.2      |

> The Attention LSTM outperforms the baseline across all metrics, capturing both trend and seasonality better.

---

## 5. Forecast Examples
- **Baseline Forecast**: `Outputs/baseline_forecast_example.png`  
  - Forecast tends to slightly underpredict peak months.
- **Attention Forecast**: `Outputs/attention_forecast_example.png`  
  - Forecast closely follows historical seasonality and peaks.

---

## 6. Attention Analysis
- Attention weights for a representative test sample are saved in:
  - CSV: `Outputs/attention_weights_test_sample.csv`  
  - PNG: `Outputs/attention_weights_test_sample.png`  

- **Insights**:
  - The model pays higher attention to the most recent months in the encoder for each decoder step.
  - Seasonal patterns are recognized, showing repeated focus on months with similar historical patterns.

---

## 7. Conclusion
- Both models provide accurate forecasts for the AirPassengers dataset.  
- The Attention LSTM offers better performance metrics and interpretable attention patterns.  
- This demonstrates that attention mechanisms can improve multi-step forecasting on small seasonal datasets.

---

## 8. Next Steps
- Experiment with different encoder/decoder lengths to optimize performance.  
- Incorporate external features like economic or holiday data.  
- Compare deep learning forecasts with classical statistical models (ARIMA, Prophet) for benchmarking.

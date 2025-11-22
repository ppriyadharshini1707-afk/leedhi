# AirPassengers — Time Series Forecasting with LSTM and Attention

## Project Overview
This project performs multi-step forecasting on the publicly available AirPassengers dataset,
which contains monthly international airline passenger counts. The goal is to compare two deep learning architectures:

1. **Baseline Seq2Seq**: LSTM encoder → LSTM decoder
2. **Seq2Seq with Bahdanau Attention**: Adds attention to improve forecasting and interpretability

The workflow includes exploratory data analysis (EDA), preprocessing, hyperparameter tuning, model training, evaluation (MAE, RMSE, MAPE), and visualization of attention weights to interpret the model’s predictions.

---

## Project Structure
AirPassengers_Forecasting/
├── train_airpassengers.ipynb       # Main script: EDA, preprocessing, training, evaluation
├── README.md                     # Human-readable project description (this file)
├── report.md                     # Submission-ready report with metrics and interpretation
├── requirements.txt              # Optional: Python dependencies
├── Outputs/                      # Folder where all outputs are saved
│   ├── baseline_model.h5
│   ├── attention_model.h5
│   ├── model_metrics.csv
│   ├── grid_search_results.csv
│   ├── plot_timeseries.png
│   ├── stl_decomposition.png
│   ├── attention_weights_test_sample.csv
│   ├── attention_weights_test_sample.png
│   ├── adf_results.json
│   └── hyperparams.json
└── datasets/                     # Optional: store CSV locally if needed
    └── airline-passengers.csv

---

## Outputs
All generated files are saved in the `Outputs/` folder:

- **Forecasting Models**: `baseline_model.h5`, `attention_model.h5`
- **Evaluation Metrics**: `model_metrics.csv`, `grid_search_results.csv`
- **Visualizations**: `plot_timeseries.png`, `stl_decomposition.png`, `attention_weights_test_sample.csv` and `.png`
- **Preprocessing & Metadata**: `adf_results.json`, `hyperparams.json`

---

## How to Run (Recommended: Google Colab)
1. Open a new Colab notebook
2. Upload `train_airpassengers.ipynb` or paste the code into a cell
3. Install dependencies (optional):
 !pip install statsmodels tensorflow scikit-learn matplotlib
4. Run the script:
 !python train_airpassengers.ipynb
5. Inspect the `Outputs/` folder for metrics, models, and plots


## Dataset Information
- **Source (Public)**: [Airline Passengers Dataset — J. Brownlee GitHub](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv)
- Contains monthly totals of international airline passengers

> Using a public dataset satisfies the assignment requirement to use a publicly available data source.


## Next Steps
- Analyze `Outputs/model_metrics.csv` for model performance
- Interpret attention weights from `Outputs/attention_weights_test_sample.csv` and `.png`
- Prepare a submission-ready `report.md` with:
  - Forecast results
  - Comparison of baseline vs. attention LSTM
  - Insights from attention visualization


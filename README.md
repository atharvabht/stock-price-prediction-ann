# 📈 Stock Market Price Prediction Using Artificial Neural Network (ANN)

A machine learning project that predicts the next day's stock closing price using a multi-layer Artificial Neural Network (ANN) trained on historical and live stock market data fetched from Yahoo Finance (`yfinance`).

---

## 🚀 Features

- 📊 Fetches historical and live stock market data using `yfinance`
- 🧠 Multi-layer Feedforward ANN with Backpropagation
- 📉 Time-series preprocessing using a sliding window approach
- 📈 Predicts the next day's closing stock price
- 📊 Performance evaluation using RMSE and MAPE
- 💾 Saves the trained ANN model for future predictions
- 📉 Visualizes Actual vs Predicted stock prices

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- yfinance
- Matplotlib

---

## 📂 Project Structure

```
StockPrice_Prediction/
│
├── ANN_Stock_Prediction.ipynb      # Main notebook
├── data_loader.py                  # Fetches stock data
├── preprocessing.py                # Data preprocessing & scaling
├── model.py                        # ANN model architecture
├── train.py                        # Training & evaluation pipeline
├── ann_stock_model.h5              # Saved trained model
└── README.md
```

---

## ⚙️ How It Works

1. Fetches historical stock data from Yahoo Finance.
2. Selects OHLCV (Open, High, Low, Close, Volume) features.
3. Normalizes the data using MinMaxScaler.
4. Creates sliding-window sequences for time-series learning.
5. Trains a Feedforward ANN using backpropagation.
6. Evaluates predictions using RMSE and MAPE.
7. Fetches live data to predict the next trading day's closing price.

---

## 📊 Evaluation Metrics

The model performance is evaluated using:

- **RMSE (Root Mean Squared Error)** – Measures prediction error in stock price units.
- **MAPE (Mean Absolute Percentage Error)** – Measures percentage prediction error.

---

## 📷 Sample Output

- Actual vs Predicted Stock Price Graph
- Next-Day Stock Price Prediction
- RMSE & MAPE Evaluation

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/atharvabht/stock-price-prediction-ann.git
```

Move into the project folder:

```bash
cd stock-price-prediction-ann
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Run using Jupyter Notebook

Open:

```
ANN_Stock_Prediction.ipynb
```

Run all cells sequentially.

### Or run using Python

```bash
python train.py
```

---

## 📌 Future Improvements

- Implement LSTM/GRU models for better time-series forecasting
- Add technical indicators (RSI, MACD, Moving Averages)
- Support multiple stock symbols
- Hyperparameter optimization
- Deploy as a web application using Streamlit or Flask

---

## 📚 Learning Outcomes

This project demonstrates:

- Artificial Neural Networks (ANN)
- Time-Series Forecasting
- Data Preprocessing
- Model Evaluation
- Financial Data Analysis
- Live Data Integration using APIs

---

## 👨‍💻 Author

**Atharva Bhat**

- GitHub: https://github.com/atharvabht
- LinkedIn: https://www.linkedin.com/in/atharvabhat/

---

⭐ If you found this project helpful, consider giving it a **Star** on GitHub!

import yfinance as yf
import pandas as pd


def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Fetch historical stock data using yfinance.
    """
    df = yf.download(ticker, period=period, interval=interval)
    if df.empty:
        raise ValueError("No data fetched. Check ticker or internet connection.")
    
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df.dropna(inplace=True)
    return df

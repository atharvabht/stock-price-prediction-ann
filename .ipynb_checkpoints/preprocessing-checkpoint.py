import numpy as np
from sklearn.preprocessing import MinMaxScaler


class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.close_index = 3  # Close price column index

    def fit_transform(self, data):
        return self.scaler.fit_transform(data)

    def transform(self, data):
        return self.scaler.transform(data)

    def create_sequences(self, data, window_size=60):
        X, y = [], []

        for i in range(window_size, len(data)):
            X.append(data[i - window_size:i])
            y.append(data[i, self.close_index])

        return np.array(X), np.array(y)

    def inverse_close_price(self, scaled_close):
        dummy = np.zeros((1, 5))
        dummy[0, self.close_index] = scaled_close
        return self.scaler.inverse_transform(dummy)[0, self.close_index]

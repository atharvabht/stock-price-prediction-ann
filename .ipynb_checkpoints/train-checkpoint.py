import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

from data_loader import fetch_stock_data
from preprocessing import DataPreprocessor
from model import build_ann_model


def train_and_evaluate(
    ticker="NVDA",
    window_size=60,
    epochs=50,
    batch_size=32
):
    # Load data
    df = fetch_stock_data(ticker)
    data = df.values

    # Preprocess
    preprocessor = DataPreprocessor()
    scaled_data = preprocessor.fit_transform(data)
    X, y = preprocessor.create_sequences(scaled_data, window_size)

    # Train-test split (time-based)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build model
    model = build_ann_model(window_size, X.shape[2])

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1
    )

    # Predict
    preds_scaled = model.predict(X_test)

    # Inverse scaling
    y_actual = [preprocessor.inverse_close_price(v) for v in y_test]
    y_pred = [preprocessor.inverse_close_price(v[0]) for v in preds_scaled]

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mape = mean_absolute_percentage_error(y_actual, y_pred)

return model, preprocessor, y_actual, y_pred, rmse, mape

if __name__ == "__main__":
    model, preprocessor, y_actual, y_pred, rmse, mape = train_and_evaluate()    print("RMSE:", rmse)
    print("MAPE:", mape)
    
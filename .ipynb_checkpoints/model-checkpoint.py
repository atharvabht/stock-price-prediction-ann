from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten


def build_ann_model(window_size: int, num_features: int):
    model = Sequential([
        Flatten(input_shape=(window_size, num_features)),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1, activation='linear')
    ])

    model.compile(
        optimizer='adam',
        loss='mean_squared_error'
    )

    return model

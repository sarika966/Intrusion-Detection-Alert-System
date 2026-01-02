import os
# This line hides the oneDNN info messages to keep your terminal clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, Flatten, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load and Preprocess
# Fixed path: changed "../data/..." to "../dataset/..."
print("--- Loading Dataset ---")
data = pd.read_csv("../dataset/intrusion_data.csv")
X = data.drop("Label", axis=1).values
y = data["Label"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for CNN/LSTM: (samples, features, 1)
X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Build CNN Model
def build_cnn(input_shape):
    model = Sequential([
        # kernel_size=2 is safer for datasets with few features
        Conv1D(64, kernel_size=2, activation='relu', input_shape=input_shape),
        Flatten(),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 3. Build LSTM Model
def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=False),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Train CNN
print("\n--- Training CNN ---")
cnn = build_cnn((X.shape[1], 1))
cnn.fit(X_train, y_train, epochs=5, batch_size=32)
# Fixed path: changed "../models/..." to "../model/..."
cnn.save("../model/cnn_model.h5")

# Train LSTM
print("\n--- Training LSTM ---")
lstm = build_lstm((X.shape[1], 1))
lstm.fit(X_train, y_train, epochs=5, batch_size=32)
# Fixed path: changed "../models/..." to "../model/..."
lstm.save("../model/lstm_model.h5")

print("\n✅ Deep Learning models saved in /model/ folder!")
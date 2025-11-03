import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import ModelCheckpoint
import joblib
import os

DATA_PATH = "C:/Users/Lenovo/Downloads/DL_mini_project/Deep-Learning-Projects-main/data/heart_disease_cleveland.csv.csv"
MODEL_PATH = "models/heart_model.h5"
SCALER_PATH = "models/scaler.pkl"
TEST_DATA_PATH = "data/test_data.csv"

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    print("Columns:", df.columns)
    print(df.head())
    df = df.dropna()
    X = df.drop('condition', axis=1)
    y = df['condition']
    return X, y


def preprocess_data(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def build_model(input_dim):
    model = Sequential([
        Dense(32, input_dim=input_dim, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_model(X_train, y_train):
    os.makedirs('models', exist_ok=True)
    model = build_model(X_train.shape[1])
    checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max')
    model.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.2, callbacks=[checkpoint])
    return model

def main():
    X, y = load_data(DATA_PATH)
    X_scaled, scaler = preprocess_data(X)
    joblib.dump(scaler, SCALER_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    # Save test data for prediction
    test_df = pd.DataFrame(X_test, columns=X.columns)
    test_df['target'] = y_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)
    model = train_model(X_train, y_train)
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy:.2f}")

if __name__ == "__main__":
    main()
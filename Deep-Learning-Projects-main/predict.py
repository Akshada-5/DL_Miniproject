import pandas as pd
from tensorflow.keras.models import load_model
import joblib

SCALER_PATH = "models/scaler.pkl"
MODEL_PATH = "models/heart_model.h5"
TEST_DATA_PATH = "data/test_data.csv"

def load_test_data(csv_path):
    df = pd.read_csv(csv_path)
    X_test = df.drop('target', axis=1)
    y_test = df['target']
    return X_test, y_test

def predict_on_test():
    X_test, y_test = load_test_data(TEST_DATA_PATH)
    # No scaling needed, as data already scaled and saved during training
    model = load_model(MODEL_PATH)
    preds = model.predict(X_test)
    preds_bin = (preds > 0.5).astype(int).flatten()
    return preds_bin, y_test.values

def main():
    preds, y_true = predict_on_test()
    print("Predictions (1=Heart Disease, 0=No Heart Disease):")
    print("Predicted:", preds)
    print("Actual:   ", y_true)

if __name__ == "__main__":
    main()
Heart Disease Prediction Project
 Heart Disease Prediction
 This project predicts the likelihood of heart disease in patients using deep learning (a neural
 network) and structured patient data. It demonstrates how to train a model, save it, and use it later
 for predictions on new data.
 
 ###Requirements
 Install dependencies using:
 pip install -r requirements.txt
 Dependencies include:- pandas- numpy- scikit-learn- tensorflow- joblib


 ###How to Use
 1. Train the Model
 python scripts/train_model.py- Trains the neural network on the dataset.- Saves:
  - models/heart_model.h5 -> trained model
  - models/scaler.pkl -> feature scaler- Training progress and validation accuracy are displayed in the console.
 2. Make Predictions
python scripts/predict.py- Input CSV: sample_input.csv (without the 'target' column)- Output: predictions printed in console (1 = Heart Disease, 0 = No Heart Disease)
 
 ###How It Works
 1. Load dataset and separate features (X) and target (y)
 2. Preprocess features using StandardScaler
 3. Build a Multi-Layer Perceptron:
   - Input layer: 16 neurons, ReLU activation
   - Hidden layer: 8 neurons, ReLU activation
   - Output layer: 1 neuron, Sigmoid activation
 4. Train the model and validate
 5. Save trained model and scaler
 6. Predict on new data using saved model and scaler
 Notes- The models/ folder is automatically created if it does not exist.- For Windows paths, use raw strings (e.g., r"C:\path\to\data.csv") in your scripts.- Small datasets may lead to overfitting; traditional ML models can perform similarly.
 License
 Open-source for educational purposes.
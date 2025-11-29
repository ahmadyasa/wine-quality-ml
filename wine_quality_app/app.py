from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('id3_wine_model.pkl')  # atau 'nb_wine_model.pkl'

feature_names = [
    "Fixed Acidity", "Volatile Acidity", "Citric Acid", "Residual Sugar",
    "Chlorides", "Free Sulfur Dioxide", "Total Sulfur Dioxide", "Density",
    "pH", "Sulphates", "Alcohol"
]

@app.route('/')
def home():
    return render_template('index.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(request.form[f'f{i}']) for i in range(11)]
        pred = model.predict([features])[0]
        return render_template('index.html', features=feature_names, prediction=f"Kualitas Anggur: {pred}")
    except Exception as e:
        return render_template('index.html', features=feature_names, prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
from flask import Flask, request, render_template
import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')
    else:
        data = CustomData(
            terminal_voltage=float(request.form.get('terminal_voltage')),
            terminal_current=float(request.form.get('terminal_current')),
            temperature=float(request.form.get('temperature')),
            time=float(request.form.get('time')),
            capacity=float(request.form.get('capacity')),
            cycle=int(request.form.get('cycle'))
        )
        pred_df = data.get_data_as_dataframe()
        print(pred_df)
        predict_pipeline = PredictPipeline()
        results = predict_pipeline.Predict(features=pred_df)
        soh_percentage = float(results[0][0]) * 100
        return render_template('home.html', results=soh_percentage)
        
if __name__ == "__main__":
    app.run(host='0.0.0.0',port=5000)
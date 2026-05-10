# diabetes_prediction_logisticRegression

This project trains a diabetes prediction model using logistic regression and provides a simple Flask frontend for predictions.

## Files

- `diabetes_prediction_using_logistic_regression.ipynb` - notebook for training and evaluating the model
- `diabetes.csv` - input dataset
- `diabetes_logistic_model.pkl` - trained logistic regression model (saved)
- `diabetes_scaler.pkl` - feature scaler used for preprocessing
- `app.py` - Flask app for prediction and model download
- `templates/index.html` - web form for user input
- `requirements.txt` - Python dependencies

## Run the web frontend

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the Flask app:

```bash
python app.py
```

3. Open the browser at:

```
http://127.0.0.1:5000
```

4. Use the form to predict diabetes risk.

5. Click the "Download trained model" link to download `diabetes_logistic_model.pkl`.

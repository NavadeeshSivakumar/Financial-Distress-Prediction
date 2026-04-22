from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('../model/model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['roa']),        # x2
            float(request.form['roe']),        # x5
            float(request.form['net_income']), # x8
            float(request.form['profit_margin']), # x10
            float(request.form['total_assets']),  # x12
            float(request.form['liquidity']),     # x23
            float(request.form['cash_flow']),     # x25
            float(request.form['debt_ratio']),    # x36
            float(request.form['leverage']),      # x46
        ]

        features = np.array(features).reshape(1, -1)
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] * 100

        return render_template('result.html',
            prediction=prediction,
            probability=round(probability, 2)
        )
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)
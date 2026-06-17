from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    mean_radius = float(request.form['mean_radius'])
    mean_texture = float(request.form['mean_texture'])
    mean_perimeter = float(request.form['mean_perimeter'])
    mean_area = float(request.form['mean_area'])
    mean_smoothness = float(request.form['mean_smoothness'])

    features = [[
        mean_radius,
        mean_texture,
        mean_perimeter,
        mean_area,
        mean_smoothness
    ]]

    prediction = model.predict(features)

    probability = model.predict_proba(features)

    confidence = round(max(probability[0]) * 100, 2)

    if prediction[0] == 1:
        result = "Benign (Non-Cancerous)"
    else:
        result = "Malignant (Cancerous)"

    return render_template(
        'result.html',
        result=result,
        confidence=confidence
    )

if __name__ == '__main__':
    app.run(debug=True)
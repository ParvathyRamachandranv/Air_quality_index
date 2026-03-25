import os
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__) # Initialize the Flask app
model = pickle.load(open('random_forest_regression_model.pkl', 'rb')) # Load theclear saved model
@app.route('/')
def home():
    # This renders the main page when you open the website
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1.Grab values from the HTML form
    int_features = [float(x) for x in request.form.values()]
    
    # 2.Convert to a format the model understands (array)
    final_features = [np.array(int_features)]
    
    # 3.Make the prediction using your loaded model
    prediction = model.predict(final_features)
    
    # 4.Round the result for the user
    output = round(prediction[0], 2)

    # 5.Send the result back to index.html
    return render_template('index.html', prediction_text=f'Predicted AQI: {output}')

if __name__ == "__main__":
    #app.run(debug=True)
    port = int(os.environ.get('PORT', 5000))    
    app.run(host='0.0.0.0', port=port)   # no debug=True

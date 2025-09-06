from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load models and encoders
model = joblib.load('xgb.joblib')
oh = joblib.load('onehot_encoder.joblib')
le = joblib.load('label_encoder.joblib')

@app.route('/')
def home():
    return render_template('home.html')  # Shows home page

@app.route('/predict', methods=['GET'])
def predict_page():
    return render_template('index.html')  # Shows predict page (your form)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        layer = int(request.form['layer'])
        extruder_temp = int(request.form['extruder_temp'])
        bed_temp = int(request.form['bed_temp'])
        print_speed = int(request.form['print_speed'])
        fan_speed = int(request.form['fan_speed'])
        material_type = request.form['material_type']

        input_df = pd.DataFrame({
            'Layer': [layer],
            'Extruder_Temperature': [extruder_temp],
            'Bed_Temperature': [bed_temp],
            'Print_Speed': [print_speed],
            'Fan_Speed': [fan_speed],
            'Material_Type': [material_type]
        })

        encoded_array = oh.transform(input_df[['Material_Type']])
        encoded_cols = oh.get_feature_names_out(['Material_Type'])
        encoded_df = pd.DataFrame(encoded_array, columns=encoded_cols)

        X_input = pd.concat([
            input_df[['Layer', 'Extruder_Temperature', 'Bed_Temperature', 'Print_Speed', 'Fan_Speed']].reset_index(drop=True),
            encoded_df.reset_index(drop=True)
        ], axis=1)

        prediction = model.predict(X_input)
        status_label = le.inverse_transform(prediction)[0]

        return render_template('index.html', prediction=status_label)

    except Exception as e:
        return f"Error: {e}"

@app.route('/contact')
def contact():
    return render_template('contact.html')  # Renders the contact page

if __name__ == '__main__':
    app.run(debug=True)

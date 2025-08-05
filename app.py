# app.py - FIXED VERSION

from flask import Flask, request, render_template, jsonify
import numpy as np
import pickle
import pandas as pd

# Initialize the Flask application
app = Flask(__name__)

# --- Load the Trained Model ---
try:
    with open('crop_yield_predictor.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    print("Model loaded successfully!")
    
    # Try to get feature names from the model
    if hasattr(model, 'feature_names_in_'):
        EXPECTED_COLUMNS = model.feature_names_in_.tolist()
        print("Using feature names from model:", EXPECTED_COLUMNS)
    else:
        # IMPORTANT: Replace this with the EXACT order from your training data
        # Get this by running: print(X.columns.tolist()) in your training notebook
        EXPECTED_COLUMNS = [
            'Temperature_C',           # These should be in the EXACT order
            'Rainfall_mm',             # from your training data
            'Sunlight_Hours',
            'Pesticide_Usage_tonnes',
            'Fertilizer_Usage_kg_per_hectare', 
            'Irrigation_Hours',
            'Crop_Type_encoded',
            'Soil_Type_encoded'
        ]
        print("Using manual feature order:", EXPECTED_COLUMNS)
        
except FileNotFoundError:
    print("Model file not found! Make sure 'crop_yield_predictor.pkl' is in the same directory.")
    model = None
    EXPECTED_COLUMNS = []

# --- Define Mappings ---
CROP_TYPE_MAPPING = {
    "Wheat": 0, "Maize": 1, "Rice": 2, "Soybeans": 3,
    "Potatoes": 4, "Barley": 5, "Sugarcane": 6
}

SOIL_TYPE_MAPPING = {
    "Loamy": 0, "Clay": 1, "Sandy": 2, "Silty": 3, "Peaty": 4
}

@app.route('/')
def home():
    """Renders the main page with the input form."""
    return render_template('index.html', 
                         crop_mapping=CROP_TYPE_MAPPING, 
                         soil_mapping=SOIL_TYPE_MAPPING)

@app.route('/predict', methods=['POST'])
def predict():
    """Receives form data, makes a prediction, and returns it."""
    if not model:
        return jsonify({'error': 'Model is not loaded. Cannot make predictions.'}), 500

    try:
        # Get all data from the form
        form_data = {
            'Temperature_C': float(request.form['temperature']),
            'Rainfall_mm': float(request.form['rainfall']),
            'Sunlight_Hours': float(request.form['sunlight']),
            'Pesticide_Usage_tonnes': float(request.form['pesticide']),
            'Fertilizer_Usage_kg_per_hectare': float(request.form['fertilizer']),
            'Irrigation_Hours': float(request.form['irrigation']),
            'Crop_Type_encoded': CROP_TYPE_MAPPING[request.form['crop_type']],
            'Soil_Type_encoded': SOIL_TYPE_MAPPING[request.form['soil_type']]
        }

        # Create DataFrame with correct column order
        input_df = pd.DataFrame([form_data])
        
        # CRITICAL: Reorder columns to match training data
        input_df = input_df.reindex(columns=EXPECTED_COLUMNS)
        
        # Verify all columns are present
        if input_df.isnull().any().any():
            missing_cols = input_df.columns[input_df.isnull().any()].tolist()
            return jsonify({'error': f'Missing columns: {missing_cols}'}), 400
        
        print("Input DataFrame columns:", input_df.columns.tolist())
        print("Expected columns:", EXPECTED_COLUMNS)
        print("Input shape:", input_df.shape)
        
        # Make prediction
        prediction = model.predict(input_df)
        output = float(prediction[0])  # Convert to Python float
        
        return jsonify({'predicted_yield': output})

    except KeyError as e:
        return jsonify({'error': f'Missing form field: {str(e)}'}), 400
    except ValueError as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)

# DEBUGGING HELPER: Uncomment to check your model's feature names
# if model and hasattr(model, 'feature_names_in_'):
#     print("Model was trained with these feature names:")
#     for i, name in enumerate(model.feature_names_in_):
#         print(f"  {i}: {name}")
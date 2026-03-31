#!/usr/bin/env python3
"""
Diabetes Prediction – Flask Web Application
============================================

Serves the prediction UI and REST API.
Requires the model to be trained first:
    python train_model.py

Then start the server:
    python app.py
"""

from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import os
import warnings
warnings.filterwarnings('ignore')

# Import everything ML-related from the training module
from train_model import (
    load_saved_model,
    train_and_save,
    predict as run_predict,
    MODEL_PATH,
    SCALER_PATH,
)

app = Flask(__name__)
app.secret_key = 'diabetes_prediction_app_2025'


# ── Model initialisation ──────────────────────────────────────────────────────

def init_model():
    """
    Load the persisted model if it exists, otherwise train a fresh one.
    Returns (model, scaler, feature_names, is_ready).
    """
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            print("Loading existing model …")
            model, scaler, feature_names = load_saved_model()
        else:
            print("No saved model found – training now …")
            model, scaler, feature_names = train_and_save()
        return model, scaler, feature_names, True

    except Exception as exc:
        print(f"Could not initialise model: {exc}")
        return None, None, None, False


MODEL, SCALER, FEATURE_NAMES, MODEL_READY = init_model()


# ── Helper ────────────────────────────────────────────────────────────────────

def _safe_predict(input_dict: dict):
    """Wrapper around train_model.predict that returns (result | None, error | None)."""
    if not MODEL_READY:
        return None, "Model not available."
    try:
        result = run_predict(input_dict, MODEL, SCALER, FEATURE_NAMES)
        return result, None
    except Exception as exc:
        return None, str(exc)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    """Home page – renders the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submissions from the prediction page."""
    try:
        input_data = {
            'Pregnancies':             float(request.form.get('pregnancies', 0)),
            'Glucose':                 float(request.form.get('glucose', 0)),
            'BloodPressure':           float(request.form.get('blood_pressure', 0)),
            'SkinThickness':           float(request.form.get('skin_thickness', 0)),
            'Insulin':                 float(request.form.get('insulin', 0)),
            'BMI':                     float(request.form.get('bmi', 0)),
            'DiabetesPedigreeFunction': float(request.form.get('diabetes_pedigree', 0)),
            'Age':                     float(request.form.get('age', 0)),
        }

        if any(v < 0 for v in input_data.values()):
            flash('Please enter valid positive values for all fields.', 'error')
            return redirect(url_for('home'))

        result, error = _safe_predict(input_data)

        if error:
            flash(f'Prediction failed: {error}', 'error')
            return redirect(url_for('home'))

        return render_template('result.html', prediction=result, input_data=input_data)

    except Exception as exc:
        flash(f'An error occurred: {exc}', 'error')
        return redirect(url_for('home'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    JSON REST endpoint.

    Request body (application/json):
        {
            "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
            "SkinThickness": 20, "Insulin": 80, "BMI": 28.5,
            "DiabetesPedigreeFunction": 0.5, "Age": 33
        }
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON body provided'}), 400

    result, error = _safe_predict(data)
    if error:
        return jsonify({'error': error}), 400

    return jsonify(result)


@app.route('/about')
def about():
    """About page – displays model metadata."""
    model_info = {
        'is_trained':    MODEL_READY,
        'feature_count': len(FEATURE_NAMES) if FEATURE_NAMES else 0,
        'model_type':    'Random Forest with Synthetic Data Enhancement',
    }
    return render_template('about.html', model_info=model_info)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Starting Diabetes Prediction Web Application")
    print("=" * 60)

    if not MODEL_READY:
        print("Model failed to load. Run:  python train_model.py")
    else:
        port       = int(os.environ.get('PORT', 5000))
        debug_mode = os.environ.get('DEBUG', 'False').lower() == 'true'

        print(f"📱 Listening on  http://0.0.0.0:{port}")
        app.run(debug=debug_mode, host='0.0.0.0', port=port)
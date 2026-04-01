#!/usr/bin/env python3
"""
Diabetes Prediction - Model Training
Run: python train_model.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

MODEL_PATH  = 'model/diabetes_model.pkl'
SCALER_PATH = 'model/diabetes_scaler.pkl'

RAW_COLUMNS = {
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to the 8 raw Pima columns."""

    # Binned categories
    df['BMI_Category']      = pd.cut(df['BMI'],            bins=[0,18.5,25,30,35,100], labels=[0,1,2,3,4]).astype(float)
    df['Age_Group']         = pd.cut(df['Age'],            bins=[0,25,35,45,55,100],   labels=[0,1,2,3,4]).astype(float)
    df['Glucose_Category']  = pd.cut(df['Glucose'],        bins=[0,100,126,200],        labels=[0,1,2]).astype(float)
    df['BP_Category']       = pd.cut(df['BloodPressure'],  bins=[0,80,90,100,200],      labels=[0,1,2,3]).astype(float)
    df['Pregnancy_Risk']    = pd.cut(df['Pregnancies'],    bins=[-1,0,2,5,20],          labels=[0,1,2,3]).astype(float)

    # Composite scores
    g = (df['Glucose'] - 44)  / (155 + 1e-8)
    b = (df['BMI']     - 18.2) / (48.9 + 1e-8)
    a = (df['Age']     - 21)   / (60   + 1e-8)
    df['Health_Risk_Score']         = g*0.4 + b*0.3 + a*0.2 + df['DiabetesPedigreeFunction']*0.1
    df['Metabolic_Syndrome_Score']  = (df['BMI'] >= 30).astype(int) + (df['Glucose'] >= 100).astype(int) + (df['BloodPressure'] >= 85).astype(int)

    # Interactions & transforms
    df['BMI_Age_Interaction']   = df['BMI'] * df['Age'] / 100
    df['Glucose_BMI_Ratio']     = df['Glucose'] / (df['BMI'] + 1e-8)
    df['Pregnancies_Age_Ratio'] = df['Pregnancies'] / (df['Age'] + 1)
    df['Log_Insulin']           = np.log1p(df['Insulin'])
    df['Log_DiabetesPedigree']  = np.log1p(df['DiabetesPedigreeFunction'])
    df['BMI_Squared']           = df['BMI']     ** 2
    df['Age_Squared']           = df['Age']     ** 2
    df['Glucose_Squared']       = df['Glucose'] ** 2

    return df


def load_dataset() -> pd.DataFrame:
    return pd.read_csv("dataset/diabetes.csv")

def train_and_save() -> tuple[RandomForestClassifier, StandardScaler, list[str]]:
    """Train, evaluate, persist, and return (model, scaler, feature_names)."""
    df = load_dataset()

    if set(df.columns) == RAW_COLUMNS:
        print("Engineering features …")
        df = engineer_features(df)

    X, y = df.drop('Outcome', axis=1), df['Outcome']
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=42)
    model.fit(X_train_s, y_train)

    print(f"Train acc: {model.score(X_train_s, y_train):.3f}  |  Test acc: {model.score(X_test_s, y_test):.3f}")

    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved → {MODEL_PATH} | {SCALER_PATH}")

    return model, scaler, feature_names


def load_saved_model() -> tuple[RandomForestClassifier, StandardScaler, list[str]]:
    """Load persisted model + scaler; raise FileNotFoundError if missing."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        raise FileNotFoundError("pkl files not found – run train_model.py first.")

    model, scaler = joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)
    df = load_dataset()
    feature_names = [c for c in df.columns if c != 'Outcome']
    print(f"Model loaded | features: {len(feature_names)}")
    return model, scaler, feature_names


def predict(input_dict: dict, model, scaler, feature_names: list[str]) -> dict:
    """Predict diabetes risk from the 8 raw Pima features."""
    df_in = pd.DataFrame([input_dict])

    if len(feature_names) > 8:
        df_in = engineer_features(df_in)

    for feat in feature_names:
        if feat not in df_in.columns:
            df_in[feat] = 0.0

    scaled = scaler.transform(df_in[feature_names])
    pred   = model.predict(scaled)[0]
    proba  = model.predict_proba(scaled)[0]

    return {
        'prediction':              int(pred),
        'probability_no_diabetes': float(proba[0]),
        'probability_diabetes':    float(proba[1]),
        'confidence':              float(max(proba)),
    }


if __name__ == '__main__':
    print("Diabetes Prediction – Model Training\n" + "="*45)
    train_and_save()
    print("Done. Start the app: python app.py")
import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import train_model as tm
except ImportError as e:
    sys.exit(f"Could not import train_model.py – make sure it is in the same folder.\n   {e}")

# Support both old name (create_engineered_features) and new name (engineer_features)
_engineer = getattr(tm, 'engineer_features', None) or getattr(tm, 'create_engineered_features', None)
if _engineer is None:
    sys.exit("Could not find feature engineering function in train_model.py")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, matthews_corrcoef, log_loss, brier_score_loss,
)

MODEL_PATH  = os.path.join(SCRIPT_DIR, 'diabetes_model.pkl')
SCALER_PATH = os.path.join(SCRIPT_DIR, 'diabetes_scaler.pkl')
RAW_COLUMNS = {
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
}


def separator(title: str = '', width: int = 55):
    if title:
        print(f"\n{'─'*width}\n  {title}\n{'─'*width}")
    else:
        print('─' * width)


def get_model_and_data():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model, scaler, feature_names = tm.load_saved_model()

    df = tm.load_dataset()
    if set(df.columns) == RAW_COLUMNS:
        df = _engineer(df)

    X = df.drop('Outcome', axis=1)[feature_names]
    y = df['Outcome']

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return model, scaler, scaler.transform(X_test), y_test, X, y, feature_names


def print_confusion_matrix(y_true, y_pred):
    separator("Confusion Matrix")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"                Predicted")
    print(f"                No    Yes")
    print(f"  Actual No  [ {tn:3d}   {fp:3d} ]  ")
    print(f"  Actual Yes [ {fn:3d}   {tp:3d} ] ")
    
def print_classification_report(y_true, y_pred):
    separator("Full Classification Report")
    print(classification_report(y_true, y_pred, target_names=['No Diabetes', 'Diabetes']))


def main():
    model, scaler, X_test_s, y_test, X_full, y_full, feature_names = get_model_and_data()
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    print_confusion_matrix(y_test, y_pred)
    print_classification_report(y_test, y_pred)
    separator(width=55)

if __name__ == '__main__':
    main()
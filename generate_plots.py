import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import train_model as tm

_engineer = getattr(tm, 'engineer_features', None) or getattr(tm, 'create_engineered_features', None)

MODEL_PATH  = os.path.join(SCRIPT_DIR, 'diabetes_model.pkl')
SCALER_PATH = os.path.join(SCRIPT_DIR, 'diabetes_scaler.pkl')
RAW_COLUMNS = {
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
}

OUT_DIR = SCRIPT_DIR
CM_PATH   = os.path.join(OUT_DIR, 'graphs/confusion_matrix.png')
HEAT_PATH = os.path.join(OUT_DIR, 'graphs/feature_correlation_heatmap.png')

# ── Palette ───────────────────────────────────────────────────────────────────
BG      = '#0f1117'
SURFACE = '#1a1d27'
ACCENT  = '#6c63ff'
RED     = '#ff6b6b'
GREEN   = '#43d98c'
TEXT    = '#e8e8f0'
SUBTEXT = '#9090b0'

plt.rcParams.update({
    'figure.facecolor':  BG,
    'axes.facecolor':    SURFACE,
    'axes.edgecolor':    '#2e2e4a',
    'axes.labelcolor':   TEXT,
    'xtick.color':       SUBTEXT,
    'ytick.color':       SUBTEXT,
    'text.color':        TEXT,
    'font.family':       'DejaVu Sans',
    'grid.color':        '#2e2e4a',
    'grid.linewidth':    0.6,
})


def load_model_and_data():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model, scaler, feature_names = tm.load_saved_model()
    else:
        print("⚙️  Training model …")
        model, scaler, feature_names = tm.train_and_save()

    df = tm.load_dataset()
    if set(df.columns) == RAW_COLUMNS:
        df = _engineer(df)

    X = df.drop('Outcome', axis=1)[feature_names]
    y = df['Outcome']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_test_s = scaler.transform(X_test)
    return model, X_test_s, y_test, df, feature_names


# ── 1. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(model, X_test_s, y_test):
    y_pred = model.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    labels = np.array([
        [f"TN\n{tn}", f"FP\n{fp}"],
        [f"FN\n{fn}", f"TP\n{tp}"],
    ])

    # Normalised for colour intensity
    cm_norm = cm.astype(float) / cm.sum()

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)

    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        cm_norm, annot=labels, fmt='', cmap='Blues',
        linewidths=2, linecolor=BG,
        annot_kws={'size': 18, 'weight': 'bold', 'color': TEXT},
        xticklabels=['No Diabetes', 'Diabetes'],
        yticklabels=['No Diabetes', 'Diabetes'],
        cbar=False, ax=ax,
    )

    # Cell background tints
    for (r, c), val in np.ndenumerate(cm_norm):
        colour = GREEN if r == c else RED
        ax.add_patch(mpatches.FancyBboxPatch(
            (c + 0.05, r + 0.05), 0.9, 0.9,
            boxstyle='round,pad=0.02',
            linewidth=0, color=colour, alpha=val * 0.55 + 0.1,
            transform=ax.transData, zorder=0,
        ))

    total   = cm.sum()
    acc     = (tn + tp) / total
    recall  = tp / (tp + fn)
    prec    = tp / (tp + fp)

    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', color=TEXT, pad=14)
    ax.set_xlabel('Predicted Label', fontsize=12, labelpad=10)
    ax.set_ylabel('Actual Label',    fontsize=12, labelpad=10)
    ax.tick_params(labelsize=11)

    stats = f"Accuracy {acc:.1%}   |   Precision {prec:.1%}   |   Recall {recall:.1%}   |   n={total}"
    fig.text(0.5, 0.02, stats, ha='center', fontsize=10, color=SUBTEXT)

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(CM_PATH, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved → {CM_PATH}")


# ── 2. Feature Correlation Heatmap ───────────────────────────────────────────

def plot_correlation_heatmap(df, feature_names):
    # Use only the raw 8 features + Outcome for a clean, readable heatmap
    raw_cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
                'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
    cols = [c for c in raw_cols if c in df.columns]
    corr = df[cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))   # upper triangle mask

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)

    cmap = sns.diverging_palette(230, 15, s=85, l=45, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap,
        vmin=-1, vmax=1, center=0,
        annot=True, fmt='.2f',
        annot_kws={'size': 9, 'color': TEXT},
        linewidths=1.5, linecolor=BG,
        square=True, ax=ax,
        cbar_kws={'shrink': 0.75, 'label': 'Pearson r'},
    )

    ax.set_title('Feature Correlation Heatmap', fontsize=16,
                 fontweight='bold', color=TEXT, pad=14)
    ax.tick_params(axis='x', labelsize=10, rotation=30)
    ax.tick_params(axis='y', labelsize=10, rotation=0)

    # Style the colour-bar
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(TEXT)
    cbar.ax.tick_params(labelcolor=TEXT, labelsize=9)

    plt.tight_layout()
    fig.savefig(HEAT_PATH, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved → {HEAT_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\nGenerating plots …\n")
    model, X_test_s, y_test, df, feature_names = load_model_and_data()
    plot_confusion_matrix(model, X_test_s, y_test)
    plot_correlation_heatmap(df, feature_names)
    print("\nAll plots saved.\n")

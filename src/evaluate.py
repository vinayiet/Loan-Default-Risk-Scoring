import matplotlib

matplotlib.use('Agg')  # draw to files, no window
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, recall_score, roc_auc_score)


def log_evaluation_plots(model, X, y, threshold, prefix='test'):
    p = model.predict_proba(X)[:, 1]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    RocCurveDisplay.from_predictions(y, p, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y, p, ax=axes[1])
    CalibrationDisplay.from_predictions(y, p, n_bins=10, strategy='quantile', ax=axes[2])
    ConfusionMatrixDisplay.from_predictions(y, p >= threshold, ax=axes[3])
    axes[3].set_title(f'Confusion matrix at threshold {threshold}')
    fig.tight_layout()
    mlflow.log_figure(fig, f'{prefix}_evaluation.png')
    plt.close(fig)


def age_slice_report(model, df, features, target, threshold):
    d = df.copy()
    d['p'] = model.predict_proba(d[features])[:, 1]
    d['age_band'] = pd.cut(d['age'], [17, 30, 40, 50, 60, 70, 120])
    rows = []
    for band, g in d.groupby('age_band', observed=True):
        if g[target].nunique() < 2:
            continue
        flagged = g['p'] >= threshold
        rows.append({
            'age_band': str(band), 'n': len(g),
            'default_rate': round(g[target].mean(), 4),
            'roc_auc': round(roc_auc_score(g[target], g['p']), 4),
            'recall': round(recall_score(g[target], flagged), 4),
            'flag_rate': round(flagged.mean(), 4),
        })
    return pd.DataFrame(rows)


def log_permutation_importance(model, X, y, n_repeats=5):
    r = permutation_importance(model, X, y, scoring='roc_auc',
                               n_repeats=n_repeats, random_state=42, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax)
    ax.set_xlabel('Drop in ROC-AUC when this column is shuffled')
    fig.tight_layout()
    mlflow.log_figure(fig, 'permutation_importance.png')
    plt.close(fig)
    return imp
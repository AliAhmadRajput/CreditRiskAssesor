import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline_parts import Cleaner, RateFiller, Features

OUT = Path(__file__).parent / 'report'


def baseline_scores(X_train, y_train, X_test, y_test):
    scores = {}

    # Dummy: never looks at features, so feed it a column of zeros
    dummy = DummyClassifier(strategy='prior').fit(np.zeros((len(X_train), 1)), y_train)
    q = dummy.predict_proba(np.zeros((len(X_test), 1)))[:, 1]
    scores['Dummy (predicts the base rate)'] = {
        'roc_auc': float(roc_auc_score(y_test, q)),
        'pr_auc': float(average_precision_score(y_test, q))}

    # Logistic regression: same cleaning, plus the imputing and scaling it needs
    logreg = Pipeline([
        ('clean', Cleaner()), ('fill', RateFiller()), ('feats', Features()),
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000))])
    logreg.fit(X_train, y_train)
    q = logreg.predict_proba(X_test)[:, 1]
    scores['Logistic regression'] = {
        'roc_auc': float(roc_auc_score(y_test, q)),
        'pr_auc': float(average_precision_score(y_test, q))}
    return scores


def build_report_assets(pipe, X_train, y_train, X_test, y_test, thr):
    OUT.mkdir(exist_ok=True)
    p = pipe.predict_proba(X_test)[:, 1]
    pred = (p >= thr).astype(int)

    # Integrity check on a clone, so pipe stays untouched
    shuffled = clone(pipe).fit(X_train, np.random.RandomState(0).permutation(y_train))
    shuffled_auc = roc_auc_score(y_test, shuffled.predict_proba(X_test)[:, 1])

    m = {
        'rows': int(len(X_train) + len(X_test)),
        'base_rate': float(y_test.mean()),
        'roc_auc': float(roc_auc_score(y_test, p)),
        'pr_auc': float(average_precision_score(y_test, p)),
        'brier': float(brier_score_loss(y_test, p)),
        'threshold': float(thr),
        'precision': float(precision_score(y_test, pred)),
        'recall': float(recall_score(y_test, pred)),
        'shuffled_auc': float(shuffled_auc),
        'duplicates_overlap': int(X_train.merge(X_test).shape[0]),
        'baselines': baseline_scores(X_train, y_train, X_test, y_test),
    }
    (OUT / 'metrics.json').write_text(json.dumps(m, indent=2))

    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=['Repaid', 'Default']).plot()
    plt.title(f'Cutoff {thr:.2f}'); plt.savefig(OUT / 'confusion.png', dpi=150); plt.close()

    PrecisionRecallDisplay.from_predictions(y_test, p)
    plt.savefig(OUT / 'pr_curve.png', dpi=150); plt.close()

    CalibrationDisplay.from_predictions(y_test, p, n_bins=10)
    plt.savefig(OUT / 'calibration.png', dpi=150); plt.close()

    print('wrote', OUT / 'metrics.json')
    return m
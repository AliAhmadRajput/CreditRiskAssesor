from pipeline_parts import *
from report_assets import build_report_assets

import shap, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, PrecisionRecallDisplay)
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier

import numpy as np
import pandas as pd

import kagglehub

import joblib
import json, os

os.makedirs('report', exist_ok=True)

path = kagglehub.dataset_download("rizqi01/ps4e9-original-data-loan-approval-prediction")

df = pd.read_csv(path + '/credit_risk_dataset.csv')

def general_amends(df):
    df['cb_person_default_on_file'] = [1  if i=='Y' else 0 for i in df['cb_person_default_on_file']]
    cat_columns = df[['loan_grade', 'loan_intent', 'person_home_ownership']]
    df.drop(columns=cat_columns, inplace=True)

    encoder = OneHotEncoder(sparse_output=False)
    cat_columns_encoded = encoder.fit_transform(cat_columns)
    cat_columns_encoded = pd.DataFrame(cat_columns_encoded, columns=encoder.get_feature_names_out(cat_columns.columns))
    df = pd.concat([df, cat_columns_encoded], axis=1)
    return df

df = general_amends(df)
df = df.drop_duplicates().reset_index(drop=True)

X = df.drop(columns='loan_status')
y = df['loan_status']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

pipe.fit(X_train, y_train)

p = pipe.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, p), average_precision_score(y_test, p))

print(cross_val_score(pipe, X_train, y_train, cv=5, scoring='roc_auc').mean())

def best_threshold():
    strat_kfld = StratifiedKFold(random_state= 42, n_splits=5, shuffle=True)
    cv = cross_val_predict(pipe, X_train, y_train, cv=strat_kfld, method='predict_proba')[:,-1]
    prc, rcl, thr = precision_recall_curve(y_train, cv)

    f2 = (5 * prc * rcl) / (4* prc + rcl + 1e-9)

    return thr[np.argmax(f2[:-1])]

best_thr = best_threshold()


def dumping():
    X_all = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
    y_all = pd.concat([y_train, y_test], axis=0).reset_index(drop=True)

    final = clone(pipe).fit(X_all, y_all)
    joblib.dump({
        'pipe': final, 'threshold': float(best_thr), 'raw_cols': X_all.columns}, 'credit_pipeline.joblib'
    )
dumping()    
def shapley():
    def preprocess(pipe, X):
        d = X
        for name, step in pipe.steps[:-1]:
            d = step.transform(d)
        return d

    Xt = preprocess(pipe, X_test.sample(2000, random_state=42))
    explainer = shap.TreeExplainer(pipe.named_steps['model'])
    sv = explainer(Xt)

    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.tight_layout(); plt.savefig('shap_beeswarm.png', dpi=150); plt.close()

    shap.plots.bar(sv, max_display=15, show=False)
    plt.tight_layout(); plt.savefig('shap_bar.png', dpi=150); plt.close()

    shap.plots.waterfall(sv[0], show=False)
    plt.tight_layout(); plt.savefig('shap_waterfall.png', dpi=150); plt.close()

metrics = build_report_assets(pipe, X_train, y_train, X_test, y_test, best_thr)
shapley()
print(metrics)
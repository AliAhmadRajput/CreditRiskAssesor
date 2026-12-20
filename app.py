from flask import Flask, jsonify, render_template, redirect, request, url_for, session, abort,send_from_directory
import joblib
import numpy as np
import pandas as pd
import shap, matplotlib.pyplot as plt
from pathlib import Path

from explain import make_explainer, top_reasons, waterfall_png, cleanup


BASE = Path(__file__).parent
art = joblib.load(BASE / 'credit_pipeline.joblib')
pipe, thr, RAW_COLS = art['pipe'], art['threshold'], art['raw_cols']
explainer = make_explainer(pipe)  

REPORT_DIR = Path(__file__).parent / 'report'

app = Flask(__name__)
app.secret_key = 'something'


@app.route("/")
def home():
    return render_template('index.html')

@app.route("/model", methods=['GET', 'POST'])
def model():

    risk = flagged = None

    if (request.method=='POST'):
        
        f = request.form

        age        = float(f['age'])
        income     = float(f['income'])
        loan_amnt  = float(f['loan_amnt'])

        row = {c: 0 for c in RAW_COLS}          # all dummies start at 0
        row.update({
            'person_age': age,
            'person_income': income,
            'person_emp_length': float(f['emp_len']),
            'loan_amnt': loan_amnt,
            'loan_int_rate': float(f['loan_int_rate']) if f['loan_int_rate'] else np.nan,
            'loan_percent_income': loan_amnt / income,
            'cb_person_default_on_file': 1 if f['defaulter'] == 'yes' else 0,
            'cb_person_cred_hist_length': float(f['cred_hist']),
        })
        row[f"loan_grade_{f['loan_grade']}"] = 1
        row[f"loan_intent_{f['loan_intent']}"] = 1
        row[f"person_home_ownership_{f['home_ownership']}"] = 1

        X = pd.DataFrame([row])[RAW_COLS]       # exact columns and order
        risk = float(pipe.predict_proba(X)[0, 1])
        flagged = int(risk >= thr)  

        print(risk, thr, risk >= thr)

        #reason for approval or decline
        
        try:
            reasons = top_reasons(pipe, explainer, X, k=3)
        except Exception as e:
            print('SHAP error:', e)
            reasons = []
        
        # shap graph
        try:
            cleanup()
            plot = waterfall_png(pipe, explainer, X)
        except Exception as e:
            print('Waterfall error:', e)
            plot = None

        session['plot'] = plot
        
        session['reasons'] = reasons

        return redirect(url_for('prediction', risk =risk, flagged=flagged, reasons=reasons))

    return render_template('model.html')    

@app.route('/prediction')
def prediction():

    risk = request.args.get('risk', type=float)
    flagged = request.args.get('flagged', type=int) == 1
    reasons = session.get('reasons',[])
    plot = session.get('plot')

    session['risk'] = risk
    session['flagged'] = bool(flagged)
    session['reasons'] = reasons
    print(reasons)
    return render_template('results.html', risk=risk, flagged=int(flagged), reasons=reasons, plot=plot)

from flask import render_template_string, abort, url_for
import json

def pct(value):
    return f"{value:.1%}"
@app.route('/report')
def report():

    report_file = REPORT_DIR / 'index.html'
    metrics_file = REPORT_DIR / 'metrics.json'

    if not report_file.exists() or not metrics_file.exists():
        abort(404, 'Report not built yet. Run build_report.py first.')

    # Load the HTML template
    with open(report_file, 'r', encoding='utf-8') as f:
        template = f.read()

    # Load model metrics
    with open(metrics_file, 'r', encoding='utf-8') as f:
        m = json.load(f)

    # Chart URLs
    img = {
        'confusion': url_for('report_asset', filename='confusion.png'),
        'pr_curve': url_for('report_asset', filename='pr_curve.png'),
        'calibration': url_for('report_asset', filename='calibration.png'),
        'shap_bar': url_for('report_asset', filename='shap_bar.png'),
        'shap_beeswarm': url_for('report_asset', filename='shap_beeswarm.png'),
        'shap_waterfall': url_for('report_asset', filename='shap_waterfall.png')
    }

    return render_template_string(
        template,
        m=m,
        img=img,
        pct=pct
    )


@app.route('/report-assets/<path:filename>')
def report_asset(filename):
    return send_from_directory(
        REPORT_DIR,
        filename,
        max_age=0
    )

if __name__ == "__main__":
    app.run(debug=True)

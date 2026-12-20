import numpy as np, shap
import  uuid, os, time, threading
import matplotlib
matplotlib.use('Agg')                      
import matplotlib.pyplot as plt

LABELS = {
    # Affordability
    'person_income':       ('Lower income', 'Higher income'),
    'loan_percent_income': ('Loan is large relative to income', 'Loan is small relative to income'),
    'loan_burden':         ('Heavy yearly interest cost for this income', 'Light yearly interest cost for this income'),
    'loan_amnt':           ('Larger loan amount', 'Smaller loan amount'),

    # Price of risk
    'loan_int_rate':       ('High interest rate', 'Low interest rate'),

    # History
    'cb_person_default_on_file':  ('Prior default on file', 'No prior default on file'),
    'cb_person_cred_hist_length': ('Short credit history', 'Long credit history'),
    'cred_to_age':         ('Credit history is short for this age', 'Credit history is long for this age'),
    'cred_to_income':      ('Short credit history for this income', 'Long credit history for this income'),

    # Stability
    'person_age':          ('Age profile linked to higher risk', 'Age profile linked to lower risk'),
    'person_emp_length':   ('Short employment history', 'Long employment history'),
    'career_stability':    ('Short time in work relative to age', 'Long time in work relative to age'),
    'work_start_age':      ('Later start to working life', 'Earlier start to working life'),

    # Housing (show only the true category)
    'person_home_ownership_RENT':     ('Renting', ''),
    'person_home_ownership_OWN':      ('', 'Owns a home'),
    'person_home_ownership_MORTGAGE': ('', 'Has a mortgage'),
    'person_home_ownership_OTHER':    ('Other housing situation', ''),

    # Loan grade
    'loan_grade_A': ('', 'Top loan grade (A)'),
    'loan_grade_B': ('', 'Strong loan grade (B)'),
    'loan_grade_C': ('Mid loan grade (C)', 'Mid loan grade (C)'),
    'loan_grade_D': ('Weak loan grade (D)', ''),
    'loan_grade_E': ('Weak loan grade (E)', ''),
    'loan_grade_F': ('Very weak loan grade (F)', ''),
    'loan_grade_G': ('Very weak loan grade (G)', ''),

    # Loan purpose
    'loan_intent_DEBTCONSOLIDATION': ('Loan purpose: debt consolidation', ''),
    'loan_intent_HOMEIMPROVEMENT':   ('Loan purpose: home improvement', ''),
    'loan_intent_MEDICAL':           ('Loan purpose: medical', ''),
    'loan_intent_PERSONAL':          ('Loan purpose: personal', ''),
    'loan_intent_EDUCATION':         ('', 'Loan purpose: education'),
    'loan_intent_VENTURE':           ('', 'Loan purpose: venture'),

}

NICE = {
    'person_income': 'Income',
    'loan_percent_income': 'Loan as share of income',
    'loan_int_rate': 'Interest rate (%)',
    'loan_burden': 'Yearly interest vs. income',
    'loan_amnt': 'Loan amount',
    'person_emp_length': 'Years employed',
    'cb_person_default_on_file': 'Prior default',
    'cb_person_cred_hist_length': 'Credit history (years)',
    'person_home_ownership_RENT': 'Renting',
    'person_home_ownership_OWN': 'Owns home',
    'person_home_ownership_MORTGAGE': 'Has mortgage',
    'loan_intent_DEBTCONSOLIDATION': 'Purpose: debt consolidation',
    'loan_intent_HOMEIMPROVEMENT': 'Purpose: home improvement',
    'loan_intent_MEDICAL': 'Purpose: medical',
    'loan_intent_VENTURE': 'Purpose: venture',
    'loan_intent_EDUCATION': 'Purpose: education',
    'loan_intent_PERSONAL': 'Purpose: personal',
    **{f'loan_grade_{g}': f'Grade {g}' for g in 'ABCDEFG'},
}

#shap prediction
def preprocessor(pipe, X):
    d = X
    for name, step in pipe.steps[:-1]:
                d = step.transform(d)
    return d
def make_explainer(pipe):
    return shap.TreeExplainer(pipe.named_steps['model'])

def top_reasons(pipe, explainer, X, k=3):
    Xt = preprocessor(pipe, X)
    Xt = Xt[pipe.named_steps['model'].feature_names_in_]
    sv = explainer.shap_values(Xt)[0]

    order = np.argsort(-np.abs(sv))
    out = []
    for i in order:
        name = Xt.columns[i]
        if name not in LABELS:
            continue
        up, down = LABELS[name]
        text = up if sv[i] > 0 else down
        if not text:
            continue
        out.append({'text': text, 'raises': bool(sv[i] > 0), 'push': float(abs(sv[i]))})
        if len(out) == k:
            break
    return out



PLOT_DIR = 'static/waterfalls'
os.makedirs(PLOT_DIR, exist_ok=True)
_lock = threading.Lock()                   

def waterfall_png(pipe, explainer, X, max_display=8):
    model = pipe.named_steps['model']
    Xt = preprocessor(pipe, X)[model.feature_names_in_]
    e = explainer(Xt)[0]
    e = shap.Explanation(values=e.values, base_values=e.base_values, data=e.data,
                         feature_names=[NICE.get(c, c) for c in Xt.columns])

    name = f'{uuid.uuid4().hex}.png'
    with _lock:
        shap.plots.waterfall(e, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.set_size_inches(9, 5)
        fig.savefig(os.path.join(PLOT_DIR, name), dpi=120, bbox_inches='tight')
        plt.close(fig)
    return name

def cleanup(max_age=3600):
    now = time.time()
    for f in os.listdir(PLOT_DIR):
        p = os.path.join(PLOT_DIR, f)
        if now - os.path.getmtime(p) > max_age:
            os.remove(p)
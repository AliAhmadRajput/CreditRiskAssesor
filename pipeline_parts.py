import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


class Cleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        d = X.copy()
        d.loc[d['person_age'] > 100, 'person_age'] = np.nan
        d.loc[d['person_emp_length'] > 60, 'person_emp_length'] = np.nan
        return d

class RateFiller(BaseEstimator, TransformerMixin):

    def __get_grade(self, X):
        self.GRADE_COLS = [c for c in X.columns if c.startswith('loan_grade_')]
        return X[self.GRADE_COLS].idxmax(axis=1)

    def fit(self, X, y=None):
        self.rate_map = X.groupby(self.__get_grade(X))['loan_int_rate'].median()
        self.global_med = X['loan_int_rate'].median()
        self.emp_med = X['person_emp_length'].median()
        return self

    def transform(self, X):
        d = X.copy()
        d['rate_missing'] = d['loan_int_rate'].isna().astype(int)
        d['loan_int_rate'] = d['loan_int_rate'].fillna(self.__get_grade(d).map(self.rate_map))
        d['loan_int_rate'] = d['loan_int_rate'].fillna(self.global_med)  # safety net
        d['person_emp_length'] = d['person_emp_length'].fillna(self.emp_med)
        return d

    
class Features(BaseEstimator, TransformerMixin):

    def __add_features(self,X):
        d = X.copy()
        d['career_stability'] = d['person_emp_length'] / d['person_age']
        d['cred_to_age']      = d['cb_person_cred_hist_length'] / d['person_age']
        d['cred_to_income']   = d['cb_person_cred_hist_length'] / d['person_income']
        d['loan_burden']      = d['loan_amnt'] * d['loan_int_rate'] / 100 / d['person_income']
        d['work_start_age']   = d['person_age'] - d['person_emp_length']
        return d

    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        d = self.__add_features(X)
        return d.replace([np.inf, -np.inf], np.nan)


pipe = Pipeline([
    ('clean',  Cleaner()),
    ('fill',   RateFiller()),
    ('feats',  Features()),
    ('model',  XGBClassifier(eval_metric='logloss', tree_method='hist',
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=42, learning_rate= 0.05,
                             max_depth= 5, n_estimators= 400,scale_pos_weight= 1)),
])    
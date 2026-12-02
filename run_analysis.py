from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'water_potability.csv'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
FEATURES = ['ph','Hardness','Solids','Chloramines','Sulfate','Conductivity','Organic_carbon','Trihalomethanes','Turbidity']

def main():
    if not DATA.exists():
        raise FileNotFoundError(f'Missing {DATA}. Download the CSV using the link in README.md.')
    df = pd.read_csv(DATA)
    required = FEATURES + ['Potability']
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols: raise ValueError(f'Dataset is missing columns: {missing_cols}')
    df = df[required].copy()
    for c in required: df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['Potability'])
    df['Potability'] = df['Potability'].astype(int)
    X, y = df[FEATURES], df['Potability']
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    models = {
        'Decision Tree (J48-style)': DecisionTreeClassifier(criterion='entropy', random_state=42),
        'Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=300, random_state=42, class_weight=None, n_jobs=-1)
    }
    scoring = {'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1','roc_auc':'roc_auc'}
    rows=[]
    for name, model in models.items():
        pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('model', model)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        row={'model':name, **{k:float(np.mean(v)) for k,v in scores.items() if k.startswith('test_')}}
        rows.append(row)
        pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=-1)
        cm = confusion_matrix(y, pred, labels=[0,1])
        pd.DataFrame(cm, index=['actual_0','actual_1'], columns=['predicted_0','predicted_1']).to_csv(OUT/(name.lower().replace(' ','_').replace('(','').replace(')','')+'_confusion_matrix.csv'))
    pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv', index=False)
    # Potability class distribution
    y.value_counts().sort_index().rename(index={0:'Non-potable',1:'Potable'}).plot(kind='bar', title='Potability class distribution', ylabel='Samples')
    plt.tight_layout(); plt.savefig(OUT/'potability_distribution.png', dpi=160); plt.close()
    # IQR flags: counts are parameter-level, not unique sample counts
    anomaly_cols=['ph','Solids','Conductivity','Turbidity']
    summary=[]; flags=pd.DataFrame(index=df.index)
    for c in anomaly_cols:
        q1,q3=df[c].quantile([.25,.75]); iqr=q3-q1
        low,high=q1-1.5*iqr,q3+1.5*iqr
        flags[c+'_outlier']=(df[c]<low)|(df[c]>high)
        summary.append({'parameter':c,'Q1':q1,'Q3':q3,'IQR':iqr,'lower_limit':low,'upper_limit':high,'flagged_values':int(flags[c+'_outlier'].sum())})
    flags['any_anomaly']=flags.any(axis=1)
    flags.to_csv(OUT/'anomaly_flags.csv', index=False)
    pd.DataFrame(summary).to_csv(OUT/'iqr_summary.csv', index=False)
    print('Rows:',len(df),' | Columns:',len(df.columns))
    print(pd.DataFrame(rows).to_string(index=False))
    print('Saved outputs to',OUT)

if __name__ == '__main__': main()

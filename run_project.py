"""CMP6202 machine learning project.

This project predicts if a student will drop out, stay enrolled, or graduate.
Data: UCI dataset 697 (CC BY 4.0).
Written with ChatGPT help. Check the code and results before submitting.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'results'
FIGURES = ROOT/'figures'
DATA_SOURCE = 'https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success'
CATEGORICAL = {
    'Marital status', 'Application mode', 'Course', 'Daytime/evening attendance',
    'Previous qualification', 'Nacionality', "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
    'Displaced', 'Educational special needs', 'Debtor', 'Tuition fees up to date',
    'Gender', 'Scholarship holder', 'International',
}
CLASSES = ['Dropout','Enrolled','Graduate']


def load_dataset(local_path: str | None):
    """Open the student data and separate inputs from the answer."""
    if local_path:
        df = pd.read_csv(local_path, sep=None, engine='python')
        df.columns = df.columns.str.strip()
        if 'Target' not in df.columns:
            raise ValueError(f'Target column missing: {list(df.columns)}')
        X = df.drop(columns='Target')
        y = df['Target']
    else:
        try:
            from ucimlrepo import fetch_ucirepo
            data = fetch_ucirepo(id=697)
        except Exception as exc:
            raise RuntimeError(
                'Could not download UCI dataset 697. Check the internet connection '
                'or download data.csv from the UCI page and run: '
                'python run_project.py --data data.csv'
            ) from exc
        X = data.data.features.copy()
        y = data.data.targets.squeeze().copy()
    X.columns = X.columns.astype(str).str.strip()
    if X.columns.duplicated().any():
        raise ValueError('Duplicate feature columns after whitespace normalisation.')
    y = pd.Series(y).astype(str).str.strip()
    if len(X) != len(y):
        raise ValueError('Dataset X/y lengths do not match')
    y.index = X.index
    classes = set(y.unique())
    if classes != set(CLASSES):
        raise ValueError(f'Unexpected target classes: {sorted(classes)}')
    if len(X) < 3000:
        raise ValueError('Dataset has fewer than 3,000 rows')
    return X, y


# Prepare numbers and categories so the models can use them.
def prepare_pipeline(X, estimator):
    cat = [c for c in X.columns if c in CATEGORICAL]
    num = [c for c in X.columns if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ('numeric', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), num),
        ('categorical', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), cat),
    ], remainder='drop')
    return Pipeline([('prep', prep), ('model', clone(estimator))])


# Save a bar chart of the student outcomes.
def chart_class_counts(y_train):
    counts = y_train.value_counts().reindex(CLASSES, fill_value=0)
    fig,ax=plt.subplots(figsize=(6.2,3.4))
    bars=ax.bar(counts.index,counts.values, color=['#a55c66','#dba443','#35798b'])
    ax.set(title='Training-set outcome distribution',ylabel='Students',xlabel='Outcome')
    for bar,v in zip(bars,counts):ax.text(bar.get_x()+bar.get_width()/2,v+8,str(v),ha='center')
    fig.tight_layout();fig.savefig(FIGURES/'training_outcome_distribution.png',dpi=180);plt.close(fig)


# Save a chart comparing students' ages.
def chart_age(X_train,y_train):
    col='Age at enrollment'
    if col not in X_train.columns:return
    df=pd.DataFrame({'Age':pd.to_numeric(X_train[col],errors='coerce'),'Outcome':y_train})
    fig,ax=plt.subplots(figsize=(6.5,3.5))
    samples=[df.loc[df.Outcome==name,'Age'].dropna().values for name in CLASSES]
    ax.boxplot(samples,tick_labels=CLASSES,showfliers=False)
    ax.set(title='Age at enrolment by outcome (training set)',ylabel='Age (years)',xlabel='Outcome')
    fig.tight_layout();fig.savefig(FIGURES/'age_by_outcome.png',dpi=180);plt.close(fig)


# Save a chart of first-semester modules passed.
def chart_approved(X_train,y_train):
    col='Curricular units 1st sem (approved)'
    if col not in X_train.columns:return
    df=pd.DataFrame({'Approved':pd.to_numeric(X_train[col],errors='coerce'),'Outcome':y_train})
    samples=[df.loc[df.Outcome==name,'Approved'].dropna().values for name in CLASSES]
    fig,ax=plt.subplots(figsize=(6.5,3.5));ax.boxplot(samples,tick_labels=CLASSES,showfliers=False)
    ax.set(title='First-semester approved units by final outcome',ylabel='Units approved',xlabel='Outcome')
    fig.tight_layout();fig.savefig(FIGURES/'first_sem_approved.png',dpi=180);plt.close(fig)


# Work out how accurate the predictions are.
def scores(y_true,y_pred):
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,labels=CLASSES,average='macro',zero_division=0)
    return {'accuracy':round(float(accuracy_score(y_true,y_pred)),4),
            'macro_precision':round(float(p),4),'macro_recall':round(float(r),4),
            'macro_f1':round(float(f),4)}


# Run the full experiment and save the files for the report.
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default=None,help='Optional path to the original UCI CSV')
    args=parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True);FIGURES.mkdir(parents=True,exist_ok=True)
    # Step 1: Get the student data.
    X,y=load_dataset(args.data)
    print(f'Loaded {len(X):,} observations; {len(X.columns)} predictors; classes {y.value_counts().to_dict()}')
    # Step 2: Keep 20% of the data for a final test.
    idx_train,idx_test=train_test_split(np.arange(len(X)),test_size=.20,stratify=y,random_state=42)
    Xtr_all,Xte_all=X.iloc[idx_train].copy(),X.iloc[idx_test].copy()
    ytr,yte=y.iloc[idx_train],y.iloc[idx_test]
    chart_class_counts(ytr);chart_age(Xtr_all,ytr);chart_approved(Xtr_all,ytr)

    # Step 3: Choose four models to compare.
    estimators={
        'Majority class':DummyClassifier(strategy='most_frequent'),
        'Logistic regression':LogisticRegression(max_iter=4000,class_weight='balanced',random_state=42),
        'Decision tree':DecisionTreeClassifier(max_depth=10,min_samples_leaf=5,random_state=42,class_weight='balanced'),
        'Random forest':RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=42,class_weight='balanced_subsample',n_jobs=-1),
    }
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    records=[];final_predictions={};best_names={}
    # Step 4: Test early student information against later information.
    for phase in ['enrolment_only','after_first_year']:
        if phase=='enrolment_only':
            cols=[c for c in X.columns if not c.startswith('Curricular units 1st sem') and not c.startswith('Curricular units 2nd sem')]
        else: cols=list(X.columns)
        Xtr,Xte=Xtr_all[cols],Xte_all[cols]
        phase_cv={}
        # Train each model and calculate its scores.
        for name, estimator in estimators.items():
            pipeline=prepare_pipeline(Xtr,estimator)
            cv=cross_validate(pipeline,Xtr,ytr,cv=folds,scoring='f1_macro',n_jobs=1)
            mean=float(np.mean(cv['test_score']));std=float(np.std(cv['test_score']))
            phase_cv[name]=mean
            pipeline.fit(Xtr,ytr)
            pred=pipeline.predict(Xte)
            rec={'phase':phase,'model':name,'feature_count':len(cols),
                 'cv_f1_mean':round(mean,4),'cv_f1_std':round(std,4),**scores(yte,pred)}
            records.append(rec)
            final_predictions[(phase,name)]=pred
            print(f'{phase:18s} {name:20s} CV macro-F1={mean:.3f} +/- {std:.3f}; test macro-F1={rec["macro_f1"]:.3f}')
        best_name=max((k for k in phase_cv if k!='Majority class'),key=lambda k:phase_cv[k])
        best_names[phase]=best_name
        best_preds=final_predictions[(phase,best_name)]
        cm=confusion_matrix(yte,best_preds,labels=CLASSES)
        display=ConfusionMatrixDisplay(cm,display_labels=CLASSES)
        fig,ax=plt.subplots(figsize=(5,4));display.plot(ax=ax,cmap='Blues',colorbar=False)
        ax.set_title(f'{phase.replace("_"," ").title()}: {best_name}')
        fig.tight_layout();fig.savefig(FIGURES/f'confusion_matrix_{phase}.png',dpi=180);plt.close(fig)
        pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(OUTPUT/f'confusion_matrix_{phase}.csv')
        (OUTPUT/f'classification_report_{phase}.txt').write_text(classification_report(yte,best_preds,labels=CLASSES,zero_division=0),encoding='utf8')
        if phase=='after_first_year':
            chosen=prepare_pipeline(Xtr,estimators[best_name]).fit(Xtr,ytr)
            p=permutation_importance(chosen,Xte,yte,n_repeats=5,random_state=42,scoring='f1_macro',n_jobs=1)
            top=pd.Series(p.importances_mean,index=cols).sort_values(ascending=False).head(12).sort_values()
            fig,ax=plt.subplots(figsize=(7,4.5));ax.barh(top.index,top.values,color='#35798b')
            ax.set(title='Feature importance for best after-first-year model',xlabel='Change in macro-F1 after permutation')
            fig.tight_layout();fig.savefig(FIGURES/'permutation_importance.png',dpi=180);plt.close(fig)
            top.to_csv(OUTPUT/'permutation_importance.csv',header=['mean_f1_decrease'])
    # Step 5: Save the scores and charts.
    records_df=pd.DataFrame(records)
    records_df.to_csv(OUTPUT/'model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.1,4.5))
    names=list(estimators)
    x=np.arange(len(names));w=0.36
    for dx,phase,col in [(-w/2,'enrolment_only','#35798b'),(w/2,'after_first_year','#dba443')]:
        values=[records_df[(records_df.phase==phase)&(records_df.model==n)].cv_f1_mean.iloc[0] for n in names]
        ax.bar(x+dx,values,width=w,label=phase.replace('_',' '),color=col)
    ax.set_xticks(x,labels=names,rotation=14,ha='right');ax.set_ylabel('5-fold CV macro-F1');ax.set_ylim(0,1)
    ax.set_title('Model selection on training folds only');ax.legend()
    fig.tight_layout();fig.savefig(FIGURES/'cv_model_comparison.png',dpi=180);plt.close(fig)
    result={'dataset':{'source':DATA_SOURCE,'rows':len(X),'features':len(X.columns),'target_distribution':y.value_counts().to_dict(),
                       'missing_values':int(X.isna().sum().sum()),'train_count':len(idx_train),'test_count':len(idx_test)},
            'chosen_models_by_cv':best_names,'models':records,'run_utc':datetime.now(timezone.utc).isoformat()}
    (OUTPUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('\nSaved measured results, figures and metrics JSON. Use these values in the report; do not invent missing values.')

if __name__=='__main__':main()

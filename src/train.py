"""Machine-grouped train/validation/test split, model selection, final evaluation."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, fbeta_score, confusion_matrix, precision_recall_curve,
    PrecisionRecallDisplay, ConfusionMatrixDisplay, brier_score_loss, balanced_accuracy_score)
from sklearn.inspection import permutation_importance
from .data import ROOT, FEATURES, NUMERIC, TARGET, generate

OUT = ROOT/"artifacts"
DATA = ROOT/"data"/"synthetic_factory.csv"

def split_data(df):
    trainval, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
                          .split(df,groups=df.machine_id))
    pool=df.iloc[trainval]
    tr, va = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43)
                  .split(pool,groups=pool.machine_id))
    return pool.iloc[tr].copy(),pool.iloc[va].copy(),df.iloc[test].copy()

def pipeline(estimator):
    prep=ColumnTransformer([("numeric",StandardScaler(),NUMERIC),
                            ("type",OneHotEncoder(handle_unknown="ignore"),["machine_type"])])
    return Pipeline([("preprocess",prep),("model",estimator)])

def choose_threshold(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    f2=5*precision[:-1]*recall[:-1]/np.maximum(4*precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[np.argmax(f2)])

def evaluate(y,p,t):
    pred=p>=t
    return {"average_precision":float(average_precision_score(y,p)),
            "roc_auc":float(roc_auc_score(y,p)),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "f2":float(fbeta_score(y,pred,beta=2,zero_division=0)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "brier_score":float(brier_score_loss(y,p)),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),
            "flagged_fraction":float(pred.mean())}

def run():
    OUT.mkdir(exist_ok=True)
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists(): generate().to_csv(DATA,index=False)
    df=pd.read_csv(DATA)
    tr,va,te=split_data(df)
    assert not (set(tr.machine_id)&set(va.machine_id) or set(tr.machine_id)&set(te.machine_id) or set(va.machine_id)&set(te.machine_id))
    models={
      "Prevalence baseline":pipeline(DummyClassifier(strategy="prior")),
      "Logistic regression":pipeline(LogisticRegression(max_iter=1000,random_state=42)),
      "Random forest":pipeline(RandomForestClassifier(n_estimators=180,max_depth=9,
                              min_samples_leaf=8,random_state=42,n_jobs=2))
    }
    validation={}
    for name,model in models.items():
        model.fit(tr[FEATURES],tr[TARGET])
        p=model.predict_proba(va[FEATURES])[:,1]
        t=choose_threshold(va[TARGET],p)
        validation[name]={"threshold":t,**evaluate(va[TARGET],p,t)}
    best=max(("Logistic regression","Random forest"),key=lambda n:validation[n]["average_precision"])
    model=models[best]
    threshold=validation[best]["threshold"]
    # Test only the locked champion; no test-driven model/threshold selection.
    p=model.predict_proba(te[FEATURES])[:,1]
    metrics={"selected_model":best,"threshold":threshold,"validation":validation,
             "test":evaluate(te[TARGET],p,threshold),
             "splits":{name:{"rows":len(s),"machines":s.machine_id.nunique(),
                       "failures":int(s[TARGET].sum()),"prevalence":float(s[TARGET].mean())}
                       for name,s in [("train",tr),("validation",va),("test",te)]}}
    importance=permutation_importance(model,te[FEATURES],te[TARGET],
                    scoring="average_precision",n_repeats=5,random_state=42,n_jobs=2)
    imp=pd.DataFrame({"feature":FEATURES,"importance":importance.importances_mean,
                       "std":importance.importances_std}).sort_values("importance",ascending=False)
    imp.to_csv(OUT/"feature_importance.csv",index=False)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    joblib.dump({"model":model,"threshold":threshold,"model_name":best},OUT/"model.joblib",compress=3)
    # Dashboard defaults to one most recent held-out snapshot per machine.
    te.sort_values("snapshot_date").groupby("machine_id").tail(1).drop(columns=TARGET).to_csv(DATA.parent/"demo_snapshots.csv",index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(figsize=(6,4))
    PrecisionRecallDisplay.from_predictions(te[TARGET],p,ax=ax,name=best)
    ax.axhline(te[TARGET].mean(),linestyle="--",color="gray",label="Test prevalence")
    ax.legend(); ax.set_title("Held-out machines | precision–recall")
    fig.tight_layout(); fig.savefig(OUT/"precision_recall.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay.from_predictions(te[TARGET],p>=threshold,display_labels=["No failure","Failure"],ax=ax,cmap="Blues",colorbar=False)
    ax.set_title("Held-out test | selected threshold")
    fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png",dpi=150); plt.close(fig)
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": run()

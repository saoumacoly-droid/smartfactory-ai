"""SmartFactory AI | local Streamlit demonstration."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from src.data import FEATURES, BOUNDS, TYPES
from src.predict import score

ROOT=Path(__file__).resolve().parent
ART=ROOT/"artifacts"
st.set_page_config(page_title="SmartFactory AI",page_icon="🏭",layout="wide")
st.markdown("""<style>
.block-container {max-width: 1200px; padding-top: 2.4rem;}
[data-testid=stMetric] {background:#162d3b; color:#edf7fa; padding:18px; border-radius:12px;
border:1px solid #325160}
[data-testid=stMetricLabel], [data-testid=stMetricValue] {color:#edf7fa;}
</style>""",unsafe_allow_html=True)
@st.cache_resource
def load_bundle():
    # Only load the trusted artifact created by this project's training script.
    return joblib.load(ART/"model.joblib")
@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

st.title("SmartFactory AI")
st.caption("Predictive maintenance • Factory equipment risk monitoring")
st.warning("Portfolio demonstration • Synthetic data only. Scores are not calibrated field probabilities and must not control equipment or replace qualified maintenance decisions.")
try:
    bundle=load_bundle()
    metrics=load_metrics()
except (FileNotFoundError,ValueError,ImportError) as exc:
    st.error("Model unavailable. Run python -m src.train in the project directory with requirements installed.")
    st.stop()
st.sidebar.header("Workspace")
page=st.sidebar.radio("View",["Fleet overview","Single machine","Batch scoring","Model performance","Project notes"])
st.sidebar.divider()
st.sidebar.caption("Model")
st.sidebar.write(bundle["model_name"])
st.sidebar.caption(f"Review threshold: {bundle['threshold']:.1%}")

def render_fleet(frame):
    result=score(frame,bundle)
    result=result.sort_values("model_risk_score",ascending=False)
    cols=st.columns(3)
    n=(result.review_flag=="Review").sum()
    cols[0].metric("Snapshots scored",len(result))
    cols[1].metric("Flagged for review",int(n))
    cols[2].metric("Routine",int(len(result)-n))
    with st.container(border=True):
        st.subheader("Risk scores")
        chart=result.head(20).copy()
        chart["label"]=chart["machine_id"].astype(str) if "machine_id" in chart else chart.index.astype(str)
        if chart.label.duplicated().any():
            chart["label"]=[f"{v} · {i+1}" for i,v in enumerate(chart.label)]
        st.bar_chart(chart.set_index("label")["model_risk_score"],horizontal=True)
    st.subheader("Review queue")
    only=st.checkbox("Show flagged snapshots only")
    show=result[result.review_flag=="Review"] if only else result
    st.dataframe(show,hide_index=True,width="stretch",column_config={
        "model_risk_score":st.column_config.ProgressColumn("Risk score",format="%.3f",min_value=0,max_value=1),
        "review_flag":"Review status"})
    st.download_button("Download scored CSV",result.to_csv(index=False).encode("utf-8"),
                       "smartfactory_scored.csv","text/csv")

if page=="Fleet overview":
    st.subheader("Fleet overview")
    st.caption("Latest simulated snapshot for each of 18 machines reserved for final evaluation.")
    render_fleet(pd.read_csv(ROOT/"data"/"demo_snapshots.csv"))
elif page=="Single machine":
    st.subheader("Evaluate a sensor snapshot")
    st.caption("Enter values within the documented input ranges.")
    with st.form("snapshot"):
        kind=st.selectbox("Machine type",TYPES)
        defaults=[68.,4.,1500.,45.,115.,450.,65.]
        labels=["Temperature (°C)","Vibration (mm/s)","Speed (RPM)","Torque (Nm)",
                "Tool wear (min)","Hours since service","Load (%)"]
        left,right=st.columns(2)
        record={"machine_type":kind}
        for i,(f,v,label) in enumerate(zip(FEATURES[1:],defaults,labels)):
            low,high=BOUNDS[f]
            with (left if i%2==0 else right):
                record[f]=st.number_input(label,min_value=float(low),max_value=float(high),value=v)
        submit=st.form_submit_button("Calculate risk score",type="primary")
    if submit:
        row=score(pd.DataFrame([record]),bundle).iloc[0]
        st.metric("Model risk score",f"{row.model_risk_score:.1%}")
        st.progress(float(row.model_risk_score))
        if row.review_flag=="Review":
            st.warning("Flagged for human review. Verify sensor readings and consult the site's approved maintenance process.")
        else:
            st.info("Routine review status. A low score does not establish that equipment is safe.")
elif page=="Batch scoring":
    st.subheader("Score a CSV file")
    st.caption("Use the example file or upload a CSV with the same seven numeric sensor columns and machine type.")
    example=pd.read_csv(ROOT/"data"/"demo_snapshots.csv")
    st.download_button("Download CSV template",example.head(3).to_csv(index=False).encode(),"sensor_template.csv","text/csv")
    uploaded=st.file_uploader("Sensor snapshots",type=["csv"])
    if uploaded:
        try:
            if uploaded.size>5_000_000: raise ValueError("File is too large. Limit: 5 MB.")
            frame=pd.read_csv(uploaded)
            if len(frame)>20_000: raise ValueError("Limit: 20,000 rows.")
            render_fleet(frame)
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(str(exc))
elif page=="Model performance":
    st.subheader("Held-out test results")
    test=metrics["test"]
    a,b,c,d=st.columns(4)
    for col,key,label in [(a,"average_precision","Average precision"),(b,"roc_auc","ROC AUC"),
                           (c,"recall","Recall"),(d,"precision","Precision")]:
        col.metric(label,f"{test[key]:.1%}")
    st.caption(f"Test: {metrics['splits']['test']['rows']:,} readings across {metrics['splits']['test']['machines']} unseen machines. Failure prevalence {metrics['splits']['test']['prevalence']:.1%}.")
    a,b=st.columns(2)
    a.image(str(ART/"precision_recall.png"))
    b.image(str(ART/"confusion_matrix.png"))
    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame(metrics["validation"]).T[["average_precision","roc_auc","recall","precision","f2"]],width="stretch")
    st.subheader("Permutation feature importance")
    st.bar_chart(pd.read_csv(ART/"feature_importance.csv").set_index("feature")["importance"],horizontal=True)
    st.caption("Average drop in test average precision after shuffling a feature; not causal or a per-machine explanation.")
else:
    st.subheader("Project notes")
    st.markdown("""
- **Target:** simulated failure within the next 24 hours.
- **Scope:** snapshots from assembly, press and conveyor equipment.
- **Evaluation:** machine-disjoint 60/20/20 split; winner selected on validation average precision; operating threshold selected by validation F2.
- **Limitations:** generated relationships, independent snapshots, no sensor drift or real maintenance records. Model scores are not validated for real conditions.
- **Deployment:** collect authorized real sensor and confirmed failure data, validate prospectively across sites, assess cost and alert capacity, monitor drift, and require human review.
""")

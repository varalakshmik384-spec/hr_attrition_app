import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="HR Attrition Predictor", page_icon="📊", layout="wide")
ROOT = Path(__file__).parent

st.markdown("""<style>
.hero{background:linear-gradient(120deg,#16263A,#0F766E);padding:28px 32px;border-radius:14px;margin-bottom:18px}
.hero h1{color:white;margin:0;padding:0;font-size:2rem}.hero p{color:#D7E7E6;margin:8px 0 0}
[data-testid="stMetric"]{background:white;border-left:4px solid #0F766E;border-radius:8px;padding:12px 16px}
</style>
<div class="hero"><h1>HR Attrition Predictor</h1>
<p>Estimate an employee's risk of leaving with a Gradient Boosting classifier</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    with open(ROOT / "gradient_boosting_model.pkl", "rb") as m, open(ROOT / "preprocessor_tree.pkl", "rb") as p:
        return pickle.load(m), pickle.load(p)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "HR.csv", encoding="utf-8-sig")


def predict_proba(frame):
    return model.predict_proba(pre.transform(frame[features]))[:, 1]


model, pre = load_artifacts()
data = load_data()
features = list(pre.feature_names_in_)
X, y = data[features], (data["Attrition"] == "Yes").astype(int)

threshold = st.sidebar.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05,
                              help="Probability at or above this is flagged. 0.50 matches the notebook.")
st.sidebar.caption("Lower it to catch more leavers, at the cost of more false alarms.")
st.sidebar.info("Use the score to start a supportive conversation, not to make employment decisions. "
                "The model uses personal attributes such as age, gender and marital status.")

single, batch, perf = st.tabs(["Single employee", "Batch scoring", "Model insights"])

with single:
    groups = {
        "Personal": ["Age", "Gender", "MaritalStatus", "Education", "EducationField", "DistanceFromHome"],
        "Job": ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime"],
        "Pay": ["MonthlyIncome", "MonthlyRate", "DailyRate", "HourlyRate", "PercentSalaryHike", "StockOptionLevel"],
        "Satisfaction": ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                         "WorkLifeBalance", "JobInvolvement", "PerformanceRating"],
    }
    used = sum(groups.values(), [])
    groups["Experience"] = [f for f in features if f not in used]

    values = {}
    with st.form("employee"):
        for tab, cols in zip(st.tabs(list(groups)), groups.values()):
            grid = tab.columns(3)
            for i, name in enumerate(cols):
                s, box = X[name], grid[i % 3]
                if s.dtype.kind not in "iu":
                    options = sorted(s.unique().tolist())
                    values[name] = box.selectbox(name, options, index=options.index(s.mode()[0]))
                elif s.nunique() <= 5:
                    options = sorted(s.unique().tolist())
                    values[name] = box.selectbox(name, options, index=options.index(int(s.mode()[0])))
                else:
                    values[name] = box.number_input(name, int(s.min()), int(s.max()), int(s.median()))
        submitted = st.form_submit_button("Predict attrition risk", type="primary", width="stretch")

    if submitted:
        p = float(predict_proba(pd.DataFrame([values]))[0])
        flagged = p >= threshold
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#B91C1C" if flagged else "#0F766E"},
                   "threshold": {"value": threshold * 100, "line": {"color": "#16263A", "width": 4}}}))
        gauge.update_layout(height=280, margin=dict(t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(gauge, width="stretch")
        if flagged:
            st.error("Flagged: likely to leave. Consider a retention conversation.")
        else:
            st.success("Not flagged: likely to stay.")

with batch:
    file = st.file_uploader("Upload a CSV with the same columns as HR.csv", type="csv")
    if file:
        try:
            new = pd.read_csv(file, encoding="utf-8-sig")
            new["AttritionProbability"] = predict_proba(new).round(4)
        except (KeyError, ValueError) as err:
            st.error(f"Could not score this file. Check its columns and values against HR.csv. Details: {err}")
        else:
            new["Prediction"] = (new["AttritionProbability"] >= threshold).map({True: "Yes", False: "No"})
            a, b = st.columns(2)
            a.metric("Employees scored", len(new))
            b.metric("Flagged", int((new["Prediction"] == "Yes").sum()))
            st.dataframe(new.sort_values("AttritionProbability", ascending=False), width="stretch")
            st.download_button("Download predictions", new.to_csv(index=False), "predictions.csv", "text/csv")

with perf:
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    prob = predict_proba(X_test)
    pred = prob >= threshold
    metrics = {"Accuracy": accuracy_score(y_test, pred),
               "Precision (leavers)": precision_score(y_test, pred, zero_division=0),
               "Recall (leavers)": recall_score(y_test, pred), "ROC AUC": roc_auc_score(y_test, prob)}
    for col, (label, v) in zip(st.columns(4), metrics.items()):
        col.metric(label, f"{v:.1%}")
    st.caption(f"Test set of {len(y_test)} employees. Predicting 'stays' for everyone would score "
               f"{1 - y_test.mean():.1%} accuracy.")

    left, right = st.columns(2)
    cm = px.imshow(confusion_matrix(y_test, pred), text_auto=True, x=["Stay", "Leave"], y=["Stay", "Leave"],
                   labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Teal", title="Confusion matrix")
    left.plotly_chart(cm, width="stretch")
    names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    top = pd.Series(model.feature_importances_, index=names).nlargest(12).sort_values()
    fig = px.bar(top, orientation="h", title="Top 12 features", labels={"value": "Importance", "index": ""},
                 color_discrete_sequence=["#0F766E"]).update_layout(showlegend=False)
    right.plotly_chart(fig, width="stretch")

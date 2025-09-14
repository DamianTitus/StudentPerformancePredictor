import streamlit as st
import pandas as pd
import joblib
import io

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Performance Predictor")
st.caption("Upload CSV or enter a single student's details to predict performance (Excellent / Average / Needs Improvement).")

@st.cache_resource
def load_pipeline(path="models/sp_predictor.joblib"):
    return joblib.load(path)

def predict_df(pipeline, df):
    preds = pipeline.predict(df)
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(df).max(axis=1)
    else:
        proba = [None] * len(df)
    return preds, proba

tab1, tab2 = st.tabs(["CSV Upload", "Single Entry"])

with tab1:
    st.subheader("Batch Prediction via CSV")
    st.write("Expected columns: attendance, ia1, ia2, ia3, assignment_avg, activity_score")
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        st.write("Preview:", df.head())
        try:
            pipe = load_pipeline()
            preds, proba = predict_df(pipe, df[["attendance","ia1","ia2","ia3","assignment_avg","activity_score"]])
            out = df.copy()
            out["prediction"] = preds
            out["confidence"] = proba
            st.success("Predictions generated.")
            st.dataframe(out)

            # Download
            buf = io.StringIO()
            out.to_csv(buf, index=False)
            st.download_button("Download Predictions CSV", data=buf.getvalue(), file_name="predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Error: {e}")

with tab2:
    st.subheader("Single Student Prediction")
    col1, col2 = st.columns(2)
    with col1:
        attendance = st.number_input("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
        ia1 = st.number_input("IA1 (out of 20)", 0.0, 20.0, 15.0, 1.0)
        ia2 = st.number_input("IA2 (out of 20)", 0.0, 20.0, 15.0, 1.0)
        ia3 = st.number_input("IA3 (out of 20)", 0.0, 20.0, 15.0, 1.0)
    with col2:
        assignment_avg = st.number_input("Assignment Avg (out of 10)", 0.0, 10.0, 7.0, 0.5)
        activity_score = st.number_input("Activity Score (0-10)", 0.0, 10.0, 5.0, 0.5)

    if st.button("Predict"):
        try:
            pipe = load_pipeline()
            df = pd.DataFrame([{
                "attendance": attendance,
                "ia1": ia1,
                "ia2": ia2,
                "ia3": ia3,
                "assignment_avg": assignment_avg,
                "activity_score": activity_score
            }])
            preds, proba = predict_df(pipe, df)
            st.success(f"Prediction: **{preds[0]}**  |  Confidence: **{(proba[0]*100 if proba[0] is not None else 0):.1f}%**")
            if preds[0] == "Needs Improvement":
                st.warning("⚠️ Consider scheduling extra tutorial sessions and submitting pending assignments.")
        except Exception as e:
            st.error(f"Error: {e}")

st.info("Tip: Train the model first by running `python train.py` to generate `models/sp_predictor.joblib`.")

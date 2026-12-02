from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Wine Intelligence", page_icon="🍷", layout="wide")

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "wine_model.joblib"
DATA_PATH = ARTIFACTS / "wine_data_clean.csv"
IMPORTANCE_PATH = ARTIFACTS / "feature_importance.csv"

st.markdown("""
<style>
    .stApp {background: #fbf8f5;}
    h1, h2, h3 {color: #542735;}
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #eadde0;
        padding: 14px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run the notebook through its final 'Save artifacts' cell first.")
    st.stop()

bundle = load_bundle()
model = bundle["model"]
features = bundle["feature_names"]

st.sidebar.title("🍷 Wine Intelligence")
st.sidebar.caption("Wine quality prediction & analytics")
page = st.sidebar.radio("Navigate", ["Overview", "Predict quality", "Explore the data", "Model insights"])
st.sidebar.divider()
st.sidebar.caption(f"Selected model: {bundle['model_name']}")

if page == "Overview":
    st.title("Wine Intelligence")
    st.subheader("Discover the chemistry behind wine quality.")
    st.write("An interactive machine learning platform that estimates expert wine-quality ratings from physicochemical measurements.")
    data = load_data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Wine samples", f"{len(data):,}")
    c2.metric("Chemical features", len(features))
    c3.metric("Quality range", f"{data.quality.min():.0f}–{data.quality.max():.0f}")
    st.markdown("### What you can do")
    a, b, c = st.columns(3)
    a.info("**Predict**\n\nEnter chemical measurements and receive a model estimate.")
    b.info("**Explore**\n\nInvestigate distributions and relationships in the dataset.")
    c.info("**Understand**\n\nReview model performance and influential features.")
    st.caption("This tool estimates dataset ratings. It does not measure taste directly or guarantee personal preference.")

elif page == "Predict quality":
    st.title("Wine quality predictor")
    st.write("Adjust the physicochemical measurements below. Values are initialized to the training-data medians.")
    medians = bundle["feature_medians"]
    mins = bundle["feature_min"]
    maxs = bundle["feature_max"]
    values = {}
    left, right = st.columns(2)
    for i, feature in enumerate(features):
        container = left if i % 2 == 0 else right
        lo, hi = float(mins[feature]), float(maxs[feature])
        default = float(medians[feature])
        # Add a small margin so users can explore just outside observed ranges.
        span = max(hi - lo, abs(default) * 0.05, 0.01)
        step = max(span / 200, 0.001)
        with container:
            values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=float(lo - 0.05 * span),
                max_value=float(hi + 0.05 * span),
                value=default,
                step=float(step),
                format="%.4f"
            )
    input_df = pd.DataFrame([values], columns=features)
    if st.button("Predict wine quality", type="primary", use_container_width=True):
        prediction = float(model.predict(input_df)[0])
        st.markdown("### Model estimate")
        x, y = st.columns([1, 2])
        x.metric("Predicted quality", f"{prediction:.2f} / 10", help="Continuous regression estimate; the dataset's observed scores are integers.")
        y.write("Rounded display score")
        y.title(f"{int(np.clip(np.rint(prediction), 0, 10))} / 10")
        st.caption("This is a model estimate, not a laboratory measurement or a guarantee of how a person will rate the wine.")
        st.markdown("#### Your input profile")
        st.dataframe(input_df.T.rename(columns={0: "Entered value"}), use_container_width=True)

elif page == "Explore the data":
    st.title("Explore the wine dataset")
    data = load_data()
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(data, x="quality", nbins=10, title="Distribution of quality scores", color_discrete_sequence=["#8b3a4a"])
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        numeric = data.select_dtypes(include=np.number)
        corr = numeric.corr(numeric_only=True)[["quality"]].drop("quality").sort_values("quality")
        fig = px.bar(corr, x="quality", y=corr.index, orientation="h", title="Correlation with quality", color="quality", color_continuous_scale="RdBu")
        st.plotly_chart(fig, use_container_width=True)
    feature = st.selectbox("Choose a chemical measurement", features)
    fig = px.box(data, x="quality", y=feature, points="outliers", color_discrete_sequence=["#b77a55"], title=f"{feature.replace('_', ' ').title()} by quality score")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("View dataset sample and summary"):
        st.dataframe(data.head(20), use_container_width=True)
        st.dataframe(data.describe().T, use_container_width=True)

elif page == "Model insights":
    st.title("Model insights & evaluation")
    metrics = bundle["test_metrics"]
    a, b, c = st.columns(3)
    a.metric("Test MAE", f"{metrics['MAE']:.3f}")
    b.metric("Test RMSE", f"{metrics['RMSE']:.3f}")
    c.metric("Test R²", f"{metrics['R2']:.3f}")
    st.caption(f"Best model selected using training-set 5-fold CV MAE: {metrics['model']}.")
    if IMPORTANCE_PATH.exists():
        imp = pd.read_csv(IMPORTANCE_PATH).sort_values("importance_mean", ascending=True)
        fig = px.bar(imp, x="importance_mean", y="feature", orientation="h",
                     error_x="importance_std", title="Permutation feature importance",
                     labels={"importance_mean": "Increase in test MAE after shuffling", "feature": "Chemical feature"},
                     color_discrete_sequence=["#8b3a4a"])
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### How to interpret this")
    st.write("Permutation importance measures how much the model's test-set error changes when one feature is shuffled. Larger positive values indicate greater predictive usefulness to this fitted model. It does not show that changing the feature causes wine quality to change.")
    st.markdown("### Limitations")
    st.write("- The dataset is relatively small and represents a limited set of wine samples.")
    st.write("- Quality scores are subjective sensory ratings and are concentrated in a limited range.")
    st.write("- The model learns associations in this dataset; performance on other wine populations may differ.")
    st.write("- Predictions should support exploration, not replace expert sensory evaluation.")

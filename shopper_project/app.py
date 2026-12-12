"""
Shopper Spectrum - Streamlit app
  1) Product Recommendation: item-based collaborative filtering (top-5 similar products)
  2) Customer Segmentation : RFM -> KMeans cluster label

Needs the files the notebook saves in ./models :
  recommender.joblib, rfm_model.joblib  (rfm_segments.csv is optional, used for the segment table)
Run:  streamlit run app.py
"""
import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

MODEL_DIR = Path(r"C:\Users\Baji\Desktop\capstone\shopper_project\models")
N_RECS = 5

SEGMENT_INFO = {
    "High-Value": ("success", "Recent, frequent, big spenders.",
                   "Reward and retain: loyalty perks, early access, VIP service."),
    "Regular":    ("info", "Steady purchasers, not premium.",
                   "Grow them: bundles, cross-sell, and nudges toward higher basket value."),
    "Occasional": ("warning", "Bought recently but rarely, with small baskets (often new customers).",
                   "Encourage a second purchase: welcome series, follow-up discounts."),
    "At-Risk":    ("error", "Have not purchased in a long time, with low frequency and spend.",
                   "Win back: reactivation emails, time-limited offers, feedback survey."),
}

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    rec_path, rfm_path = MODEL_DIR / "recommender.joblib", MODEL_DIR / "rfm_model.joblib"
    missing = [p.name for p in (rec_path, rfm_path) if not p.exists()]
    if missing:
        return None, None, None, missing
    rec, rfm_model = joblib.load(rec_path), joblib.load(rfm_path)
    seg_path = MODEL_DIR / "rfm_segments.csv"
    segments = pd.read_csv(seg_path) if seg_path.exists() else None
    return rec, rfm_model, segments, []


rec, rfm_model, segments, missing = load_artifacts()
if missing:
    st.error(f"Missing model file(s) in `{MODEL_DIR}`: {', '.join(missing)}. "
             "Run the notebook first; it saves them to the `models/` folder.")
    st.stop()

saved_sklearn = rfm_model.get("sklearn_version")
if saved_sklearn and saved_sklearn != sklearn.__version__:
    st.warning(f"Models were saved with scikit-learn {saved_sklearn} but this app runs {sklearn.__version__}. "
               f"If predictions fail, run: pip install scikit-learn=={saved_sklearn}")


# ----------------------------------------------------------------------------- logic
def find_product(query: str):
    """Exact match, then substring match (most popular wins), then fuzzy match."""
    q = query.strip().upper()
    products = rec["products"]
    if q in rec["neighbors"]:
        return q, []
    contains = sorted((p for p in products if q in p), key=lambda p: -rec["popularity"].get(p, 0))
    if contains:
        return contains[0], contains[1:6]
    close = difflib.get_close_matches(q, products, n=5, cutoff=0.6)
    return (close[0], close[1:]) if close else (None, [])


def recommend(product_name: str, n: int = N_RECS):
    match, alternatives = find_product(product_name)
    if match is None:
        return None, [], []
    return match, rec["neighbors"][match][:n], alternatives


def predict_segment(recency: float, frequency: float, monetary: float) -> str:
    x = np.log1p(np.array([[recency, frequency, monetary]], dtype=float))   # same pipeline as training
    cluster = int(rfm_model["kmeans"].predict(rfm_model["scaler"].transform(x))[0])
    return rfm_model["cluster_labels"][cluster]


# ----------------------------------------------------------------------------- UI
st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for e-commerce")

tab_rec, tab_seg = st.tabs(["🎯 Product Recommendations", "🔍 Customer Segmentation"])

with tab_rec:
    st.subheader("Find similar products")
    st.write("Enter a product name and get 5 products that customers often buy alongside it.")
    product = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER",
                            key="product_input")
    if st.button("Get Recommendations", type="primary", key="rec_btn"):
        if not product.strip():
            st.warning("Please enter a product name.")
        else:
            match, results, alternatives = recommend(product)
            if match is None:
                st.error("No matching product found. Try a shorter or different keyword (e.g. 'lunch bag').")
            else:
                if match != product.strip().upper():
                    st.info(f"Showing results for the closest match: **{match}**")
                else:
                    st.success(f"Recommendations for **{match}**")
                for rank, (name, score) in enumerate(results, start=1):
                    with st.container(border=True):
                        c1, c2 = st.columns([5, 2])
                        c1.markdown(f"**{rank}. {name.title()}**")
                        c2.progress(min(max(score, 0.0), 1.0), text=f"{score:.0%} similar")
                if alternatives:
                    with st.expander("Other products matching your search"):
                        for alt in alternatives:
                            st.write(f"- {alt.title()}")

with tab_seg:
    st.subheader("Predict customer segment")
    st.write("Enter a customer's RFM values to see which segment they belong to.")
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1, key="r_in")
    frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=3, step=1, key="f_in")
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0, key="m_in")

    if st.button("Predict Cluster", type="primary", key="seg_btn"):
        label = predict_segment(recency, frequency, monetary)
        kind, description, action = SEGMENT_INFO.get(label, ("info", "", ""))
        getattr(st, kind)(f"### Segment: {label}")
        if description:
            st.write(f"**Profile:** {description}")
            st.write(f"**Suggested action:** {action}")

    if segments is not None and "Segment" in segments:
        with st.expander("How the segments look (average RFM per segment)"):
            summary = (segments.groupby("Segment")
                       .agg(Customers=("Recency", "size"), Recency_days=("Recency", "mean"),
                            Frequency=("Frequency", "mean"), Monetary=("Monetary", "mean"))
                       .round(1))
            order = [s for s in SEGMENT_INFO if s in summary.index]
            st.dataframe(summary.loc[order], use_container_width=True)

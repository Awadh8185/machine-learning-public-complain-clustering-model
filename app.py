import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import load_data
from models.kmeans_model import run_kmeans
from models.dbscan_model import run_dbscan
from models.hierarchical_model import run_hierarchical

st.set_page_config(page_title="E-Governance Complaint Clustering")
st.title("📂 E-Governance Complaint Category Predictor")

df, X, encoder = load_data()

algo = st.selectbox(
    "Select Algorithm",
    ["KMeans", "DBSCAN", "Hierarchical"]
)

user_input = st.text_area("Enter your complaint")

if st.button("Predict Category") and user_input.strip():

    vec = encoder.encode([user_input])

    # ================= KMEANS =================
    if algo == "KMeans":
        _, df_out = run_kmeans(X, df.copy())
        sims = cosine_similarity(vec, X)
        idx = sims.argmax()
        category = df_out.iloc[idx]["category"]

    # ================= DBSCAN =================
    elif algo == "DBSCAN":
        _, df_out = run_dbscan(X, df.copy())
        sims = cosine_similarity(vec, X)
        idx = sims.argmax()
        category = df_out.iloc[idx]["category"]

    # =============== HIERARCHICAL ===============
    else:
        df_out = run_hierarchical(X, df.copy())
        sims = cosine_similarity(vec, X)
        idx = sims.argmax()
        category = df_out.iloc[idx]["category"]

    st.success(f"📌 Predicted Category: **{category}**")

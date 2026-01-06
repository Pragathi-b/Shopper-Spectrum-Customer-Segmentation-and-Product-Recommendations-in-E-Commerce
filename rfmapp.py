
import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ---------------- LOAD FILES ---------------- #

BASE_PATH = "/content/drive/MyDrive/RFM_Project"
@st.cache_data
def load_data():
    return pd.read_csv(f"{BASE_PATH}/data/cleaned_data.csv")

@st.cache_resource
def load_models():
    kmeans = pickle.load(open(f"{BASE_PATH}/models/kmeans_model.pkl", "rb"))
    scaler = pickle.load(open(f"{BASE_PATH}/models/scaler.pkl", "rb"))
    product_sim = pickle.load(open(f"{BASE_PATH}/models/product_similarity.pkl", "rb"))
    return kmeans, scaler, product_sim

data = load_data()
kmeans, scaler, product_similarity = load_models()

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Clustering", "Recommendation"])

# ---------------- HOME ---------------- #
if page == "Home":
    st.title("Customer Analytics System")
    st.markdown("""
    This application provides:
    - **Customer Segmentation using RFM + KMeans**
    - **Product Recommendation using Cosine Similarity**
    """)

# ---------------- CUSTOMER SEGMENTATION ---------------- #
elif page == "Clustering":
    st.title("Customer Segmentation")

    recency = st.number_input("Recency (days since last purchase)", min_value=0)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0)

    if st.button("Predict Segment"):
        rfm_input = np.array([[recency, frequency, monetary]])
        rfm_scaled = scaler.transform(rfm_input)
        cluster = kmeans.predict(rfm_scaled)[0]

        segment_map = {
            0: "Regular Customer",
            1: "Occasional Shopper",
            2: "High-Value Customer",
            3: "At-Risk Customer"
        }

        st.success(f"This customer belongs to: **{segment_map[cluster]}**")

# ---------------- PRODUCT RECOMMENDATION ---------------- #
elif page == "Recommendation":
    st.title("Product Recommender")

    product_list = sorted(product_similarity.index.tolist())
    product = st.selectbox("Enter Product Name", product_list)

    if st.button("Recommend"):
        similarities = product_similarity[product].sort_values(ascending=False)[1:6]
        st.subheader("Recommended Products:")
        for p in similarities.index:
            st.write(f"• {p}")

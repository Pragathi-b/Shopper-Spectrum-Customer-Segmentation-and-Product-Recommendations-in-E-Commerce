# 🛍️ Customer Segmentation & Product Recommendation System

This project implements **RFM-based customer segmentation** and a **product recommendation system** using transactional retail data.  
A **Streamlit web application** is built to interactively predict customer segments and recommend products.

---

## 🔍 Features

### 1️⃣ Customer Segmentation (RFM + KMeans)
- Recency: Days since last purchase
- Frequency: Number of purchases
- Monetary: Total amount spent
- KMeans clustering used to segment customers into:
  - High-Value
  - Regular
  - Occasional
  - At-Risk

### 2️⃣ Product Recommendation System
- Collaborative filtering
- Cosine similarity on customer-product matrix
- Recommends similar products based on purchase behavior

### 3️⃣ Streamlit Web App
- Predict customer segment using RFM values
- Recommend products based on selected product
- Clean and user-friendly UI

---

## 🧠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Seaborn

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Skincare Studio",
    page_icon="💗",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #FFF8F7;
}

/* Main Heading */
h1 {
    color: #9B4D68;
    font-family: Georgia, serif;
    text-align: center;
}

/* Subheadings */
h2, h3 {
    color: #8B4560;
}

/* Buttons */
.stButton > button {
    background-color: #B76E79;
    color: white;
    border-radius: 12px;
    padding: 10px 25px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #934F60;
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FCE8EC;
}

/* Product Cards */
.product-card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #F0D5DD;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)
st.title("💗 SKINCARE STUDIO")

st.markdown(
    "<h3 style='text-align:center;'>"
    "Your Personalized Skincare Discovery Experience"
    "</h3>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "Discover skincare products that match your preferences, "
    "budget, and favorite ingredients."
    "</p>",
    unsafe_allow_html=True
)

st.divider()
st.subheader("✨ Discover Your Next Skincare Favorite")

st.write("""
Welcome to Skincare Studio!

Explore products with similar ingredients, compare prices,
and discover alternatives to products you already love.

Our recommendation engine uses machine learning to
identify products with similar ingredient profiles.
""")
@st.cache_resource
def load_model():

    folder = Path(__file__).resolve().parent

    tfidf = joblib.load(
        folder / "tfidf_vectorizer.pkl"
    )

    cosine_sim = joblib.load(
        folder / "cosine_similarity.pkl"
    )

    df = joblib.load(
        folder / "skincare_data.pkl"
    )

    return tfidf, cosine_sim, df
try:
    tfidf, cosine_sim, df = load_model()

    st.success("✅ Recommendation model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()
st.write("Total Products:", len(df))

st.write("Similarity Matrix Shape:", cosine_sim.shape)


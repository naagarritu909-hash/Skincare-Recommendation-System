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
st.write("Similarity Matrix:", cosine_sim.shape)
st.divider()

st.header("🌸 Find Your Perfect Skincare Match")

st.write(
    "Tell us your preferences and discover similar skincare products."
)
selected_product = st.selectbox(
    "🧴 Select a Skincare Product",
    df['product_name'].tolist()
)
product_type = st.selectbox(
    "💄 Choose Product Category",
    ["All Categories"] + sorted(
        df['product_type'].dropna().unique().tolist()
    )
)
budget = st.slider(
    "💰 Select Your Maximum Budget (£)",
    min_value=0,
    max_value=250,
    value=30,
    step=5
)
top_n = st.slider(
    "✨ Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)
recommend_button = st.button(
    "💗 Find My Skincare Matches",
    use_container_width=True
)
if recommend_button:

    # Find the selected product's position
    product_idx = df.index[
        df['product_name'] == selected_product
    ][0]

    # Get similarity scores
    scores = cosine_sim[product_idx]

    # Create recommendation dataframe
    recommendations = df.copy()

    recommendations['similarity_score'] = scores

    # Remove selected product
    recommendations = recommendations.drop(
        index=product_idx
    )

    # Apply budget filter
    recommendations = recommendations[
        recommendations['price_numeric'] <= budget
    ]

    # Apply category filter
    if product_type != "All Categories":

        recommendations = recommendations[
            recommendations['product_type'] == product_type
        ]

    # Sort by similarity
    recommendations = recommendations.sort_values(
        by='similarity_score',
        ascending=False
    )

    # Select top recommendations
    recommendations = recommendations.head(top_n)

    # Display results
    st.subheader("💗 Your Personalized Recommendations")

    if recommendations.empty:

        st.warning(
            "No products found. Try increasing your budget "
            "or choosing another category."
        )

    else:

        for _, row in recommendations.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### 🧴 {row['product_name']}"
                )

                st.write(
                    f"**Category:** {row['product_type']}"
                )

                st.write(
                    f"**Price:** {row['price']}"
                )

                st.write(
                    f"**Ingredient Similarity:** "
                    f"{row['similarity_score']:.1%}"
                )

                if pd.notna(row['product_url']):
                    st.link_button(
                        "🛍️ View Product",
                        row['product_url']
                    )
                    

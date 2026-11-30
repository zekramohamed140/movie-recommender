"""Movie Recommendation System - Streamlit app. Run: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# ---------- Style ----------
st.markdown("""
<style>
h1 {color: #6c5ce7;}
div[data-testid="stMetric"] {border: 1px solid #6c5ce7; border-radius: 10px; padding: 12px;}
.stButton button {background: #6c5ce7; color: white; border: none;}
</style>
""", unsafe_allow_html=True)


def split_per_user(ratings, test_frac=0.2):
    """Hide a random part of each user's ratings for evaluation."""
    test = ratings.groupby("user_id").sample(frac=test_frac, random_state=SEED)
    return ratings.drop(test.index), test


def user_item_matrix(ratings):
    """Rows = users, columns = movies, NaN = not rated."""
    return ratings.pivot_table(index="user_id", columns="movie_id", values="rating")


# ---------- 2. Models: each returns a users x movies score table ----------
def keep_top_n(sim, n):
    """Keep only the n most similar neighbours in each row (positive only)."""
    sim = sim.copy()
    np.fill_diagonal(sim, 0)
    sim[sim < 0] = 0
    if n < sim.shape[1]:
        drop = np.argsort(sim, axis=1)[:, :-n]
        np.put_along_axis(sim, drop, 0, axis=1)
    return sim


def user_based(matrix, n_neighbors=50):
    """Movies liked by similar users get a high score."""
    centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0).to_numpy()
    sim = keep_top_n(cosine_similarity(centered), n_neighbors)
    # Similarity-weighted sum of ratings. It rewards movies that many
    # neighbours rated highly, not movies rated 5 by only one person.
    scores = sim @ matrix.fillna(0).to_numpy()
    return pd.DataFrame(scores, index=matrix.index, columns=matrix.columns)


def item_based(matrix, n_neighbors=50):
    """Movies similar to the ones the user already rated highly."""
    filled = matrix.fillna(0).to_numpy()
    sim = keep_top_n(cosine_similarity(filled.T), n_neighbors)
    scores = filled @ sim
    return pd.DataFrame(scores, index=matrix.index, columns=matrix.columns)


def svd_model(matrix, n_factors=20):
    """Matrix factorization: truncated SVD of the zero-filled matrix."""
    filled = matrix.fillna(0).to_numpy()
    n_factors = min(n_factors, min(filled.shape) - 1)
    svd = TruncatedSVD(n_components=n_factors, random_state=SEED)
    scores = svd.inverse_transform(svd.fit_transform(filled))
    return pd.DataFrame(scores, index=matrix.index, columns=matrix.columns)


def popularity(matrix):
    """Baseline: everyone gets the movies with the most ratings."""
    counts = matrix.notna().sum(axis=0).to_numpy()
    scores = np.tile(counts, (len(matrix), 1))
    return pd.DataFrame(scores, index=matrix.index, columns=matrix.columns)


# ---------- 3. Recommend ----------
def recommend(scores, matrix, user_id, k=10):
    """Top-k movies the user has not rated yet."""
    if user_id not in matrix.index:
        raise ValueError(f"Unknown user id: {user_id}")
    unseen = matrix.loc[user_id].isna()
    return scores.loc[user_id][unseen].nlargest(k)


# ---------- 4. Evaluate ----------
def precision_at_k(scores, matrix, test, k=10, threshold=4):
    """Share of the top-k that the user rated >= threshold in the hidden data."""
    relevant = test[test["rating"] >= threshold].groupby("user_id")["movie_id"].apply(set)
    values = []
    for user_id, liked in relevant.items():
        if user_id in matrix.index:
            top = recommend(scores, matrix, user_id, k).index
            values.append(len(liked.intersection(top)) / k)
    return float(np.mean(values))


METHODS = {"User-based CF": user_based, "Item-based CF": item_based, "SVD": svd_model}


@st.cache_data
def load(data_file, item_file):
    df = pd.read_csv(data_file, sep="\t",
                     names=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.read_csv(item_file, sep="|", encoding="latin-1", header=None,
                         usecols=[0, 1], names=["movie_id", "title"])
    return df, movies.set_index("movie_id")["title"]


@st.cache_data
def scores_for(method, df):
    matrix = user_item_matrix(df)
    return METHODS[method](matrix), matrix


@st.cache_data
def evaluate(df, k):
    train, test = split_per_user(df)
    matrix = user_item_matrix(train)
    models = {"Popularity (baseline)": popularity, **METHODS}
    return pd.Series({name: precision_at_k(model(matrix), matrix, test, k)
                      for name, model in models.items()}, name="Precision")


# ---------- Page ----------
st.title("🎬 Movie Recommendation System")
st.caption("Collaborative filtering on MovieLens 100K")

st.sidebar.header("Data")
data_file = st.sidebar.file_uploader("Ratings file (u.data)")
item_file = st.sidebar.file_uploader("Movies file (u.item)")
if not (data_file and item_file):
    st.info("Upload u.data and u.item in the sidebar to start.")
    st.stop()

df, titles = load(data_file, item_file)
eda_tab, rec_tab, eval_tab = st.tabs(["EDA", "Recommend", "Evaluation"])

with eda_tab:
    n_users, n_movies = df.user_id.nunique(), df.movie_id.nunique()
    cols = st.columns(4)
    cols[0].metric("Users", n_users)
    cols[1].metric("Movies", n_movies)
    cols[2].metric("Ratings", len(df))
    cols[3].metric("Sparsity", f"{1 - len(df) / (n_users * n_movies):.1%}")
    st.subheader("Rating distribution")
    st.bar_chart(df.rating.value_counts().sort_index())
    stats = df.groupby("movie_id").rating.agg(["count", "mean"]).join(titles)
    st.subheader("10 most rated movies")
    st.dataframe(stats.nlargest(10, "count")[["title", "count", "mean"]], hide_index=True)
    st.subheader("Top rated movies (at least 50 ratings)")
    st.dataframe(stats[stats["count"] >= 50].nlargest(10, "mean")[["title", "mean", "count"]],
                 hide_index=True)

with rec_tab:
    user_id = st.selectbox("User ID", sorted(df.user_id.unique()))
    method = st.radio("Method", list(METHODS), horizontal=True)
    k = st.slider("Number of movies", 5, 20, 10)
    if st.button("Recommend"):
        scores, matrix = scores_for(method, df)
        top = recommend(scores, matrix, user_id, k)
        for rank, movie_id in enumerate(top.index, 1):
            st.write(f"{rank}. {titles[movie_id]}")

with eval_tab:
    st.write("20% of each user's ratings are hidden. A hit is a rating of 4 or 5.")
    results = evaluate(df, 10)
    st.subheader("Precision@10")
    st.dataframe(results.round(4))
    st.bar_chart(results)

"""Movie suggestions from the movies you like. Run: streamlit run app.py"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

# ---------- Style ----------
st.markdown("""
<style>
h1 {color: #6c5ce7; text-align: center;}
.card {border: 1px solid #6c5ce7; border-radius: 12px; padding: 12px 18px; margin-bottom: 10px;}
.card small {opacity: .7;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    """Use a local ml-100k folder if there is one, otherwise download the dataset."""
    local = Path(__file__).parent / "ml-100k"
    if (local / "u.data").exists():
        data, item = (local / "u.data").read_bytes(), (local / "u.item").read_bytes()
    else:
        with urllib.request.urlopen(URL) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        data, item = archive.read("ml-100k/u.data"), archive.read("ml-100k/u.item")
    ratings = pd.read_csv(io.BytesIO(data), sep="\t",
                          names=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.read_csv(io.BytesIO(item), sep="|", encoding="latin-1", header=None,
                         usecols=[0, 1], names=["movie_id", "title"])
    return ratings, movies.set_index("movie_id")["title"]


@st.cache_data
def item_similarity(ratings):
    """Movies are similar when the same users rate them in a similar way."""
    matrix = ratings.pivot_table(index="user_id", columns="movie_id", values="rating").fillna(0)
    return pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)


def suggest(liked_ids, similarity, ratings, n=10, min_ratings=20):
    scores = similarity[liked_ids].sum(axis=1)
    counts = ratings["movie_id"].value_counts()
    popular_enough = counts[counts >= min_ratings].index
    scores = scores[scores.index.isin(popular_enough)].drop(liked_ids, errors="ignore")
    return scores[scores > 0].nlargest(n)


st.title("🎬 What should I watch?")
st.write("Choose movies you like and get suggestions.")

ratings, titles = load()
similarity = item_similarity(ratings)

options = titles[titles.index.isin(similarity.columns)].sort_values()
liked = st.multiselect("Movies you like (type to search)", options.index.tolist(),
                       format_func=lambda movie_id: options[movie_id])
n = st.slider("How many suggestions?", 5, 20, 10)

if st.button("Suggest movies"):
    if not liked:
        st.warning("Choose at least one movie first.")
    else:
        stats = ratings.groupby("movie_id")["rating"].agg(["mean", "count"])
        top = suggest(liked, similarity, ratings, n)
        if top.empty:
            st.info("No suggestions found. Try adding another movie.")
        for movie_id in top.index:
            st.markdown(
                f"<div class='card'><b>{titles[movie_id]}</b><br><small>"
                f"⭐ {stats.loc[movie_id, 'mean']:.1f} from {int(stats.loc[movie_id, 'count'])} ratings"
                "</small></div>", unsafe_allow_html=True)

st.caption("Data: MovieLens 100K (GroupLens). Movies released up to 1998.")

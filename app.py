"""Movie suggestions from the movies you like. Run: streamlit run app.py"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# Newer MovieLens dataset (ratings up to 2018)
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MIN_RATINGS = 10

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

# ---------- Style ----------
st.markdown("""
<style>
h1 {color: #8B9A46; text-align: center;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    """Use a local ml-latest-small folder if there is one, otherwise download it."""
    names = ["ratings.csv", "movies.csv", "links.csv"]
    local = Path(__file__).parent / "ml-latest-small"
    if (local / "ratings.csv").exists():
        files = [(local / name).read_bytes() for name in names]
    else:
        with urllib.request.urlopen(URL) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        files = [archive.read("ml-latest-small/" + name) for name in names]
    ratings, movies, links = (pd.read_csv(io.BytesIO(f)) for f in files)

    movies = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)

    # Keep movies with enough ratings (this also keeps memory use small)
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= MIN_RATINGS]
    movies = movies.set_index("movieId").join(stats, how="inner")
    ratings = ratings[ratings["movieId"].isin(movies.index)]
    return ratings, movies


@st.cache_data
def item_similarity(ratings):
    """Movies are similar when the same users rate them in a similar way."""
    matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
    return pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)


def suggest(liked, chosen, years, similarity, movies, n):
    """Similar to the liked movies, or best rated if none are chosen; then filtered."""
    if liked:
        scores = similarity[liked].sum(axis=1)
        scores = scores[scores > 0].drop(liked, errors="ignore")
    else:
        scores = movies["mean"]
    info = movies.loc[scores.index]
    keep = info["year"].between(*years)
    if chosen:
        keep &= info["genres"].apply(lambda g: bool(set(g.split("|")) & set(chosen)))
    return scores[keep].nlargest(n)


@st.cache_data(ttl=86400)
def tmdb_details(tmdb_id, key):
    """Poster link and description from TMDB. Errors are not cached."""
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}?api_key={key}"
    with urllib.request.urlopen(url, timeout=10) as response:
        info = json.load(response)
    path = info.get("poster_path")
    poster = f"https://image.tmdb.org/t/p/w342{path}" if path else None
    return poster, info.get("overview", "")


def tmdb_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:   # no secrets file or no key: show the app without posters
        return None


def show(movie_id, movie, liked, similarity, movies, key):
    poster, overview = None, ""
    if key and pd.notna(movie["tmdbId"]):
        try:
            poster, overview = tmdb_details(int(movie["tmdbId"]), key)
        except Exception:
            pass
    with st.container(border=True):
        left, right = st.columns([1, 3])
        if poster:
            left.image(poster)
        else:
            left.write("🎬")
        right.subheader(movie["title"])
        right.caption(f"{movie['genres'].replace('|', ', ')} · ⭐ {movie['mean']:.1f} "
                      f"from {int(movie['count'])} ratings")
        if overview:
            right.write(overview)
        if liked:
            closest = similarity.loc[movie_id, liked].idxmax()
            right.write(f"*Because you liked {movies.loc[closest, 'title']}*")


# ---------- Page ----------
st.title("🎬 What should I watch?")
st.write("Choose movies you like, a genre, or both.")

ratings, movies = load()
similarity = item_similarity(ratings)

options = movies["title"].sort_values()
liked = st.multiselect("Movies you like (type to search)", options.index.tolist(),
                       format_func=lambda movie_id: options[movie_id])
all_genres = sorted({g for text in movies["genres"] for g in text.split("|")
                     if g != "(no genres listed)"})
chosen = st.multiselect("Genre (optional)", all_genres)
first, last = int(movies["year"].min()), int(movies["year"].max())
years = st.slider("Release year", first, last, (first, last))
n = st.slider("How many suggestions?", 5, 20, 10)

if st.button("Suggest movies"):
    if not liked and not chosen:
        st.warning("Choose a movie you like or a genre first.")
    else:
        top = suggest(liked, chosen, years, similarity, movies, n)
        if top.empty:
            st.info("No suggestions found. Try a wider year range or another genre.")
        key = tmdb_key()
        for movie_id in top.index:
            show(movie_id, movies.loc[movie_id], liked, similarity, movies, key)

st.caption("Data: MovieLens latest-small (GroupLens), F. M. Harper and J. A. Konstan, 2015.")
st.caption("This product uses the TMDB API but is not endorsed or certified by TMDB.")

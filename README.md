# 🎬 Movie Recommendation System

A recommendation system based on collaborative filtering, with a website that suggests movies from the movies and genres you like.

**Live demo:** https://movie-recommender-cldhqwb9caktstvcnmxwak.streamlit.app/
<img width="1205" height="885" alt="image" src="https://github.com/user-attachments/assets/27a4faed-090e-4e51-8c2e-2a894635aced" />

## Features
- Pick movies you like, one or more genres, or both
- Filter by release year
- Posters and descriptions from TMDB (needs an API key)
- "Because you liked ..." explanation under suggestions

## Analysis (`movie_recommendation.ipynb`)
- Exploratory data analysis
- User-item matrix
- User-based collaborative filtering (cosine similarity)
- Item-based collaborative filtering
- Matrix factorization (truncated SVD)
- Tuning on a validation split
- Evaluation with Precision@K against a popularity baseline

## Data
| Part | Dataset |
|---|---|
| Notebook | MovieLens 100K |
| Website | MovieLens latest-small (ratings up to 2018) |

## Results (Precision@10)
| Method | Precision@10 |
|---|---|
| Popularity (baseline) | 0.1325 |
| User-based CF | 0.2183 |
| Item-based CF | 0.2210 |
| **SVD** | **0.2662** |

- SVD performed best: on average 2.7 of its top 10 movies were liked in the hidden data, about twice the popularity baseline.
- User-based and item-based CF gave similar results, and both beat the baseline.
- A likely reason SVD did better is that it learns general taste patterns, so it can connect users even when they rated few of the same movies.
- Unrated movies count as misses, so Precision@10 can understate the quality of the recommendations.

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit

## Run the website
```
pip install -r requirements.txt
streamlit run app.py
```
For posters, add this to Streamlit secrets (never commit your key):
```
TMDB_API_KEY = "your_key"
```

## Run the notebook
Download and extract MovieLens 100K, install `matplotlib` and Jupyter, then run all cells.

## Credits
- F. M. Harper and J. A. Konstan (2015). The MovieLens Datasets: History and Context. GroupLens.
- This product uses the TMDB API but is not endorsed or certified by TMDB.

## Author
Zekra Mohamed - [LinkedIn](https://www.linkedin.com/in/zekra-mohamed-02b481335) - [GitHub](https://github.com/zekramohamed140)

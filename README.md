# Movie Recommendation System

## Goal
Recommend unseen movies to users with collaborative filtering.

## Dataset
MovieLens 100K: 943 users, 1682 movies, 100000 ratings, sparsity 93.7%.

## Methods
User-based CF, item-based CF and truncated SVD, compared with a popularity baseline.
Settings were tuned on a validation split. Tools: Python, Pandas, NumPy, Scikit-learn.

## Results (Precision@10)
| Method | Precision@10 |
|---|---|
| Popularity (baseline) | 0.1325 |
| User-based CF | 0.2183 |
| Item-based CF | 0.2210 |
| SVD | 0.2662 |

Best method: SVD.

## Files
- movie_recommendation.ipynb: analysis, models and evaluation
- app.py: website that suggests movies from the movies or genres you choose (uses MovieLens latest-small, with TMDB posters)

## Run
pip install -r requirements.txt matplotlib
streamlit run app.py

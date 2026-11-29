"""Streamlit app: pick and rate a few movies, get recommendations from all four models.

Run:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from src.data import load
from src.recommenders import ALL

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommender")
st.caption("Rate a few movies you've seen. Four different algorithms will suggest what to watch next. "
           "Data: MovieLens (100k ratings).")


@st.cache_resource(show_spinner="Training models…")
def setup():
    ratings, movies = load()
    models = [cls().fit(ratings, movies) for cls in ALL]
    counts = ratings.groupby("movieId").size()
    movies = movies.assign(n=movies["movieId"].map(counts).fillna(0)).sort_values("n", ascending=False)
    return models, movies.set_index("movieId")


models, movies = setup()
picks = st.multiselect("Movies you've watched", movies.index[:3000],
                       format_func=lambda m: movies.at[m, "title"], max_selections=15,
                       placeholder="Start typing a title, e.g. Toy Story")

liked = {}
if picks:
    cols = st.columns(min(len(picks), 5))
    for i, m in enumerate(picks):
        liked[m] = cols[i % 5].slider(movies.at[m, "title"][:40], 0.5, 5.0, 4.0, 0.5, key=f"r{m}")

if st.button("Recommend", type="primary", disabled=not liked):
    tabs = st.tabs([m.name for m in models])
    for tab, model in zip(tabs, models):
        with tab:
            recs = model.recommend(liked, n=10)
            if not recs:
                st.info("Not enough data for these movies. Try more popular ones.")
                continue
            st.dataframe(pd.DataFrame({
                "Movie": [movies.at[m, "title"] for m in recs],
                "Genres": [movies.at[m, "genres"].replace("|", ", ") for m in recs],
                "Ratings in data": [int(movies.at[m, "n"]) for m in recs],
            }), hide_index=True, width="stretch")
    st.caption("Popularity ignores your picks. Content-based matches genres/tags. "
               "Item-CF and SVD learn from what similar viewers liked.")

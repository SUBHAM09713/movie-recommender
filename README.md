# 🎬 Movie Recommender

[![tests](https://github.com/SUBHAM09713/movie-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/movie-recommender/actions/workflows/tests.yml)

> **Highlights**
> - Implemented and compared **4 recommenders**: popularity, content-based, item-based collaborative filtering, matrix factorization (SVD)
> - SVD reaches **precision@10 = 0.083, 60% better than the popularity baseline**, while popularity covers only 0.8% of the catalogue
> - Realistic **time-based evaluation** (train on the past, predict the future) with precision, recall, coverage and novelty
>
> **Tech:** Python · pandas · SciPy · scikit-learn · Streamlit · pytest

Rate a few movies you've watched and get personalised suggestions from **four different recommendation algorithms**, from a simple popularity baseline to matrix factorisation, all compared with a fair, time-based offline evaluation.

Built with Python, pandas, scikit-learn, SciPy and Streamlit on [MovieLens latest-small](https://grouplens.org/datasets/movielens/) (~100k ratings, ~600 users, ~9.7k movies).

![Demo: SVD recommendations for a Toy Story, Finding Nemo and Shrek fan](assets/demo.jpg)

*Rate a few movies, then compare what each algorithm suggests. Here SVD recommends The Lion King, The Incredibles and Monsters, Inc.*

## The four models

| Model | Idea | Strength | Weakness |
|---|---|---|---|
| **Popularity** (baseline) | Best-rated movies overall (Bayesian average) | Safe, simple | Same list for everyone |
| **Content-based** | TF-IDF on genres + user tags, cosine similarity | Works without other users' data, explainable | Only "more of the same" |
| **Item-based collaborative filtering** | "People who liked X also liked Y": cosine similarity between mean-centred rating columns | Finds non-obvious connections | Needs enough ratings per movie |
| **Matrix factorisation (SVD)** | Learns 40 hidden "taste" dimensions from the rating matrix; new users are *folded in* from their ratings | Captures broad taste patterns | Factors are hard to interpret |

All four share one interface, `recommend(liked_ratings, n)`, so the **same code** serves a user from the dataset and a brand-new user in the app (no retraining needed).

## Evaluation

A random train/test split would let a model "see the future". Instead, each user's **last 20% of ratings (by time)** go to the test set: we train on their past and check whether the 10 recommendations include movies they **later watched and rated ≥ 4 stars**.

| Metric | Meaning |
|---|---|
| Precision@10 | Of the 10 recommendations, how many were later liked |
| Recall@10 | Of the movies later liked, how many were recommended |
| Coverage | Share of the catalogue recommended to at least one user |
| Novelty | How un-obvious the recommendations are (higher = less mainstream) |

Results on MovieLens latest-small (610 users, last 20% of each user's ratings held out):

| Model | Precision@10 | Recall@10 | Coverage | Novelty |
|---|---|---|---|---|
| Popularity | 0.051 | 0.039 | 0.8% | 2.05 |
| Content-based | 0.010 | 0.008 | 19.6% | 6.13 |
| Item-based CF | 0.059 | 0.053 | 10.3% | 3.44 |
| Matrix factorization (SVD) | 0.083 | 0.075 | 6.2% | 2.35 |

## Run it

```bash
git clone https://github.com/SUBHAM09713/movie-recommender.git
cd movie-recommender
python -m pip install -r requirements.txt
python -m src.evaluate      # downloads MovieLens (~1 MB) on first run, then compares models
streamlit run app.py
pytest
```

## Project structure

```
├── app.py                # pick + rate movies, see all 4 models' suggestions side by side
├── src/
│   ├── data.py           # download MovieLens, per-user temporal split
│   ├── recommenders.py   # Popularity, Content-based, Item-CF, SVD
│   └── evaluate.py       # precision/recall@10, coverage, novelty
└── tests/                # synthetic "action fans vs romance fans" data
```

## Limitations

- Small dataset (600 users), so absolute numbers are low for every model. Compare the models with each other, not with a fixed target.
- Offline metrics only reward movies the user happened to watch. A great recommendation they never saw counts as a miss.
- No time-awareness (tastes change) and no diversity re-ranking yet.

## Next steps

- [ ] Hybrid model (blend content + CF scores) and tune the weight
- [ ] Implicit-feedback ALS and compare with SVD
- [ ] Add posters via the TMDB API
- [ ] Try the larger MovieLens 1M / 25M

## Author

**Subham**, B.Tech CSE (AI & ML), KL University, Vijayawada · [GitHub](https://github.com/SUBHAM09713)

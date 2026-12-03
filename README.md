# Movie Recommendation System

A lightweight, CPU-based movie recommender built with the MovieLens 100K
dataset. It recommends movies by comparing their genre profiles with cosine
similarity, and includes a held-out evaluation using the dataset's supplied
user-rating split.

## Features

- Loads and validates MovieLens movie metadata and ratings.
- Cleans movie titles and genre indicators.
- Explores rating and genre distributions with Matplotlib charts.
- Recommends the top 10 genre-similar movies for a movie title.
- Provides a searchable Streamlit app with adjustable recommendation counts
  and similarity scores.
- Handles empty, unknown, and ambiguous titles with readable messages.
- Evaluates personalized recommendations against held-out ratings using
  Precision@10, Recall@10, Hit Rate@10, and catalog coverage.
- Includes example calls and prints their actual results when the notebook is
  run.

## Project files

- `project.ipynb` — explained, end-to-end notebook.
- `app.py` — Streamlit application using the notebook's genre-based cosine
  similarity method.
- `requirements.txt` — app, notebook, and data-analysis dependencies.
- `data/raw/` — location for the downloaded archive and extracted dataset.

The app and notebook prefer the extracted dataset in `data/raw/ml-100k/`, then
the local `data/raw/ml-100k.zip` archive. If neither is available, they retrieve
the official MovieLens 100K archive over HTTPS. SSL certificate verification
remains enabled. If network access is unavailable, download `ml-100k.zip` from
the official [GroupLens MovieLens 100K page](https://grouplens.org/datasets/movielens/100k/)
and place it in `data/raw/`.

## Setup and run

Python 3.10 or later is recommended. From this project directory:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The original notebook is unchanged and can still be run separately:

```powershell
jupyter notebook project.ipynb
```

Alternatively, open `project.ipynb` in VS Code, select an available Python
kernel with the listed dependencies, and run the notebook from top to bottom.
The recommender uses CPU-friendly NumPy and pandas operations; it does not
require a GPU or scikit-learn.

## Deploy on Streamlit Community Cloud

1. Push this project folder to a GitHub repository when you are ready to publish.
   The app does not require the dataset to be committed: `data/` is excluded by
   the existing `.gitignore`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository and select `app.py` as the entry point (or use the
   project-relative path if the project is inside a larger repository).
3. Deploy. The dependencies are read from this folder's `requirements.txt`.
   When no local dataset is present, the app downloads the official MovieLens
   100K ZIP over HTTPS on its first load and caches the processed data for the
   session.

If the deployment environment cannot reach the GroupLens download host, provide
the dataset through a deployment-appropriate data source or include the
official ZIP in the app repository. No secrets or credentials are required by
this application.

## Method

Each movie is represented by a 19-column binary genre vector. The notebook
computes pairwise cosine similarity between these vectors using NumPy. The
`recommend_movies(title)` function finds the movie, excludes the input title,
and returns up to 10 movies with the most similar genre profiles. This
title-based function is content-only; it does not use a user's ratings.

For offline evaluation, the notebook uses MovieLens's provided `u1.base` and
`u1.test` split. A user's positive ratings (4 or 5) in the training split form
their content profile. Movies already rated in training are excluded from
recommendations. The recommendations are compared with the user's positive
ratings in the held-out split. Results include:

- **Precision@10** — fraction of the 10 recommendations rated positively in
  the held-out split.
- **Recall@10** — fraction of the user's held-out positive movies recovered
  in the top 10.
- **Hit Rate@10** — fraction of evaluated users receiving at least one
  held-out positive recommendation.
- **Catalog coverage** — fraction of movies recommended to at least one
  evaluated user.

These are offline ranking metrics, not guarantees of user satisfaction. The
reported user averages include users with at least one positive held-out
rating. If a user has no positive training ratings, the recommender returns no
recommendations and that user's metrics are zero. The notebook prints the
counts used in evaluation.

## Measured evaluation results

The evaluation below uses the official `u1.base`/`u1.test` split: 80,000
training ratings and 20,000 held-out ratings. User-averaged scores include 456
users with at least one held-out rating of 4 or 5.

| Metric | Score |
|---|---:|
| Precision@10 | 0.0476 (4.76%) |
| Recall@10 | 0.0224 (2.24%) |
| Hit Rate@10 | 0.3311 (33.11%) |
| Catalog coverage | 0.2402 (24.02%) |

These are the actual outputs from the notebook run on the supplied data. They
are not estimates or claims about user satisfaction.

## Example recommendations

The notebook generates the full top-10 lists from the dataset. For example:

| Input title | Example recommendations |
|---|---|
| `Toy Story` | `Aladdin and the King of Thieves (1996)` (1.000), `Aladdin (1992)` (0.866), `Goofy Movie, A (1995)` (0.866) |
| `Star Wars` | `Return of the Jedi (1983)` (1.000), `Empire Strikes Back, The (1980)` (0.913), `Starship Troopers (1997)` (0.894) |
| `Godfather, The` | `Godfather: Part II, The (1974)` (1.000), `Menace II Society (1993)` (1.000), `Dead Presidents (1995)` (1.000) |

An unknown title such as `Definitely Not a Real Movie` returns an empty result
and a helpful message rather than raising an exception.

## Generated visualizations

- `eda_overview.png` — rating distribution, common genres, and most-rated
  movies.
- `recommendation_evaluation.png` — held-out ranking metrics.

Both figures are also displayed in the executed notebook.

## Conclusion

The genre-based recommender provides fast, explainable similar-title
suggestions. On the supplied user holdout, its measured Precision@10 was
4.76%, Recall@10 was 2.24%, and Hit Rate@10 was 33.11%, with 24.02% catalog
coverage. These results show the limits of genre-only profiles for recovering
individual preferences; richer content features or collaborative signals
could be explored in a future project.

## Data source

F. Maxwell Harper and Joseph A. Konstan. *The MovieLens Datasets: History and
Context*. ACM Transactions on Interactive Intelligent Systems, 2015.
[MovieLens 100K dataset and terms](https://grouplens.org/datasets/movielens/100k/).

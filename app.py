from __future__ import annotations

import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import streamlit as st


DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "data" / "raw" / "ml-100k"
ARCHIVE_PATH = PROJECT_DIR / "data" / "raw" / "ml-100k.zip"
GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]
MOVIE_COLS = [
    "movie_id",
    "title",
    "release_date",
    "video_release_date",
    "imdb_url",
    *GENRES,
]
RATING_COLS = ["user_id", "movie_id", "rating", "timestamp"]
EVALUATION_METRICS = {
    "Precision@10": 0.0476,
    "Recall@10": 0.0224,
    "Hit Rate@10": 0.3311,
    "Catalog coverage": 0.2402,
}


def _read_movie_data(
    movie_file: BinaryIO, ratings_file: BinaryIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = pd.read_csv(
        movie_file,
        sep="|",
        header=None,
        names=MOVIE_COLS,
        usecols=range(len(MOVIE_COLS)),
        encoding="latin-1",
        engine="python",
    )
    ratings = pd.read_csv(
        ratings_file, sep="\t", header=None, names=RATING_COLS
    )
    return movies, ratings


def _clean_and_build_similarity(
    movies: pd.DataFrame, ratings: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="coerce")
    movies = movies.dropna(subset=["movie_id", "title"]).copy()
    movies["movie_id"] = movies["movie_id"].astype("int32")
    movies["title"] = movies["title"].astype(str).str.strip()
    movies = movies.drop_duplicates("movie_id").reset_index(drop=True)
    for genre in GENRES:
        movies[genre] = (
            pd.to_numeric(movies[genre], errors="coerce").fillna(0).astype("int8")
        )

    ratings = ratings.dropna(subset=RATING_COLS).copy()
    for column in ("user_id", "movie_id", "rating"):
        ratings[column] = pd.to_numeric(ratings[column], errors="coerce")
    ratings = ratings.dropna(subset=["user_id", "movie_id", "rating"])
    ratings = ratings[ratings["rating"].between(1, 5)]
    ratings["user_id"] = ratings["user_id"].astype("int32")
    ratings["movie_id"] = ratings["movie_id"].astype("int32")
    ratings["rating"] = ratings["rating"].astype("int8")
    ratings = ratings.drop_duplicates(["user_id", "movie_id"], keep="last")

    if movies.empty or ratings.empty:
        raise ValueError("The MovieLens files contain no usable movies or ratings.")

    movie_rating_counts = ratings.groupby("movie_id").size()
    movies["rating_count"] = (
        movies["movie_id"].map(movie_rating_counts).fillna(0).astype("int32")
    )
    genre_matrix = movies[GENRES].to_numpy(dtype=np.float32)
    norms = np.linalg.norm(genre_matrix, axis=1)
    dots = genre_matrix @ genre_matrix.T
    denominators = norms[:, None] * norms[None, :]
    cosine_similarity = np.divide(
        dots,
        denominators,
        out=np.zeros_like(dots, dtype=np.float32),
        where=denominators != 0,
    )
    np.fill_diagonal(cosine_similarity, 0.0)
    return movies, cosine_similarity


def _read_dataset_directory(directory: Path) -> tuple[pd.DataFrame, np.ndarray]:
    movie_path = directory / "u.item"
    ratings_path = directory / "u.data"
    with movie_path.open("rb") as movie_file, ratings_path.open("rb") as ratings_file:
        movies, ratings = _read_movie_data(movie_file, ratings_file)
    return _clean_and_build_similarity(movies, ratings)


def _read_dataset_archive(archive: zipfile.ZipFile) -> tuple[pd.DataFrame, np.ndarray]:
    movie_member = "ml-100k/u.item"
    ratings_member = "ml-100k/u.data"
    members = set(archive.namelist())
    missing = [name for name in (movie_member, ratings_member) if name not in members]
    if missing:
        raise ValueError(f"The MovieLens ZIP is missing required files: {missing}")
    with archive.open(movie_member) as movie_file, archive.open(
        ratings_member
    ) as ratings_file:
        movies, ratings = _read_movie_data(movie_file, ratings_file)
    return _clean_and_build_similarity(movies, ratings)


@st.cache_data(show_spinner="Loading the MovieLens catalog...")
def load_movie_data(
    dataset_directory: str, archive_path: str
) -> tuple[pd.DataFrame, np.ndarray]:
    directory = Path(dataset_directory)
    archive_file = Path(archive_path)
    if (directory / "u.item").is_file() and (directory / "u.data").is_file():
        return _read_dataset_directory(directory)

    if archive_file.is_file():
        with zipfile.ZipFile(archive_file) as archive:
            return _read_dataset_archive(archive)

    request = urllib.request.Request(
        DATASET_URL, headers={"User-Agent": "MovieLens-Genre-Recommender/1.0"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        return _read_dataset_archive(archive)


def recommend_movies(
    selected_movie_id: int,
    top_n: int,
    movies: pd.DataFrame,
    cosine_similarity: np.ndarray,
) -> pd.DataFrame:
    movie_rows = movies.index[movies["movie_id"].eq(selected_movie_id)]
    if movie_rows.empty:
        return pd.DataFrame(columns=["title", "genres", "similarity"])

    source_row = int(movie_rows[0])
    scores = cosine_similarity[source_row].copy()
    scores[source_row] = -1.0
    ranked_rows = [
        row
        for row in np.argsort(-scores, kind="stable")
        if row != source_row
    ][:top_n]
    recommendations = movies.loc[ranked_rows, ["title", *GENRES]].copy()
    recommendations["genres"] = recommendations[GENRES].apply(
        lambda row: ", ".join(genre for genre in GENRES if row[genre] == 1),
        axis=1,
    )
    recommendations["similarity"] = [
        float(scores[row]) for row in ranked_rows
    ]
    return recommendations[["title", "genres", "similarity"]].reset_index(drop=True)


def main() -> None:
    st.set_page_config(
        page_title="MovieLens Genre Recommender",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("MovieLens Recommender")
        st.write(
            "Explore movies with similar genre profiles using the MovieLens 100K "
            "catalog and cosine similarity."
        )
        st.markdown("---")
        st.subheader("About this project")
        st.write(
            "This is a content-based recommender. It compares each movie's "
            "19 binary genre indicators; it does not personalize suggestions "
            "from your ratings."
        )
        st.caption(
            "Data: MovieLens 100K by GroupLens. A local dataset is used when "
            "available; otherwise the official ZIP is retrieved over HTTPS."
        )

    st.title("Find your next movie")
    st.write(
        "Choose a title to discover movies with the most similar genre profiles. "
        "Search by typing into the catalog selector."
    )

    try:
        movies, cosine_similarity = load_movie_data(
            str(DATASET_DIR), str(ARCHIVE_PATH)
        )
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
        urllib.error.URLError,
        pd.errors.ParserError,
    ) as error:
        st.error("The MovieLens dataset could not be loaded.")
        st.write(
            "Check your network connection, or place the official "
            "`ml-100k.zip` archive in `data/raw/` (or extract it to "
            "`data/raw/ml-100k/`)."
        )
        st.caption(f"Details: {error}")
        st.stop()

    st.caption(
        f"Ready to explore {len(movies):,} movies · 19 genre attributes · "
        "MovieLens 100K"
    )
    selected_movie_id = st.selectbox(
        "Search and select a movie",
        options=movies["movie_id"].astype(int).tolist(),
        format_func=lambda movie_id: movies.loc[
            movies["movie_id"].eq(movie_id), "title"
        ].iloc[0],
        index=None,
        placeholder="Start typing a movie title...",
    )
    recommendation_count = st.slider(
        "Number of recommendations",
        min_value=1,
        max_value=10,
        value=5,
    )

    st.markdown("### Verified notebook evaluation")
    st.caption(
        "Offline results from the supplied MovieLens u1 holdout "
        "(80,000 training ratings; 20,000 test ratings; 456 eligible users)."
    )
    metric_columns = st.columns(4)
    for column, (name, value) in zip(metric_columns, EVALUATION_METRICS.items()):
        column.metric(name, f"{value:.2%}")

    if selected_movie_id is None:
        st.info("Select a movie above to see its closest genre matches.")
    else:
        selected_title = movies.loc[
            movies["movie_id"].eq(selected_movie_id), "title"
        ].iloc[0]
        results = recommend_movies(
            int(selected_movie_id),
            recommendation_count,
            movies,
            cosine_similarity,
        )
        st.markdown(f"### Movies similar to **{selected_title}**")
        if results.empty:
            st.warning("No recommendations are available for this selection.")
        else:
            st.dataframe(
                results,
                hide_index=True,
                width="stretch",
                column_config={
                    "title": st.column_config.TextColumn("Movie"),
                    "genres": st.column_config.TextColumn("Genres"),
                    "similarity": st.column_config.NumberColumn(
                        "Genre similarity", format="%.3f"
                    ),
                },
            )
            st.caption(
                "Scores range from 0 to 1; higher scores indicate greater "
                "overlap in the movies' genre vectors."
            )

    with st.expander("Existing project visualizations"):
        chart_columns = st.columns(2)
        chart_paths = (
            ("Dataset overview", PROJECT_DIR / "eda_overview.png"),
            (
                "Recommendation evaluation",
                PROJECT_DIR / "recommendation_evaluation.png",
            ),
        )
        displayed_chart = False
        for column, (caption, chart_path) in zip(chart_columns, chart_paths):
            if chart_path.is_file():
                column.image(str(chart_path), caption=caption, width="stretch")
                displayed_chart = True
        if not displayed_chart:
            st.info("The notebook visualization images are not available.")


if __name__ == "__main__":
    main()

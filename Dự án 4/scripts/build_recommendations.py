from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SOURCE_DIR = DATA_DIR / "ml-latest-small"

MOVIES_SOURCE = SOURCE_DIR / "movies.csv"
RATINGS_SOURCE = SOURCE_DIR / "ratings.csv"
MOVIES_OUTPUT = DATA_DIR / "movies_ready.csv"
SIMILARITIES_OUTPUT = DATA_DIR / "similarities_ready.csv"

MIN_RATINGS_PER_MOVIE = 10
MIN_COMMON_RATERS = 3
SIGNIFICANCE_THRESHOLD = 10
CANDIDATE_K = 60
FINAL_K = 20


def validate_inputs() -> None:
    missing = [
        str(path) for path in (MOVIES_SOURCE, RATINGS_SOURCE)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Thieu tep du lieu: " + ", ".join(missing)
        )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = pd.read_csv(
        MOVIES_SOURCE,
        usecols=["movieId", "title", "genres"],
        dtype={
            "movieId": "int32",
            "title": "string",
            "genres": "string"
        },
    )

    ratings = pd.read_csv(
        RATINGS_SOURCE,
        usecols=["userId", "movieId", "rating"],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32"
        },
    )

    return movies, ratings


def build_movie_table(
    movies: pd.DataFrame,
    ratings: pd.DataFrame
) -> pd.DataFrame:

    stats = (
        ratings.groupby("movieId", as_index=False)["rating"]
        .agg(average_rating="mean", rating_count="count")
    )

    result = movies.merge(stats, on="movieId", how="left")

    result["average_rating"] = (
        result["average_rating"].fillna(0).round(4)
    )

    result["rating_count"] = (
        result["rating_count"].fillna(0).astype("int32")
    )

    return result.rename(columns={"movieId": "movie_id"})


def prepare_sparse_matrix(ratings: pd.DataFrame):

    counts = ratings.groupby("movieId").size()

    valid_ids = counts[
        counts >= MIN_RATINGS_PER_MOVIE
    ].index

    filtered = ratings[
        ratings["movieId"].isin(valid_ids)
    ].copy()

    user_means = (
        filtered.groupby("userId")["rating"].transform("mean")
    )

    filtered["centered"] = (
        filtered["rating"] - user_means
    ).astype("float32")

    movie_codes, movie_ids = pd.factorize(
        filtered["movieId"], sort=True
    )

    user_codes, _ = pd.factorize(
        filtered["userId"], sort=True
    )

    matrix = csr_matrix(
        (
            filtered["centered"].to_numpy(),
            (movie_codes, user_codes)
        ),
        shape=(
            len(movie_ids),
            int(user_codes.max()) + 1
        ),
        dtype=np.float32,
    )

    # Ma tran nhi phan de dem so nguoi cung danh gia hai phim.
    observed = csr_matrix(
        (
            np.ones(len(filtered), dtype=np.int16),
            (movie_codes, user_codes)
        ),
        shape=matrix.shape,
        dtype=np.int16,
    )

    return matrix, observed, movie_ids.to_numpy(dtype=np.int32)


def build_similarity_table(
    matrix: csr_matrix,
    observed: csr_matrix,
    movie_ids: np.ndarray,
) -> pd.DataFrame:

    n_neighbors = min(
        CANDIDATE_K + 1,
        matrix.shape[0]
    )

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=n_neighbors,
        n_jobs=-1,
    )

    model.fit(matrix)

    distances, neighbor_indices = model.kneighbors(matrix)

    rows: list[dict] = []

    for source_index, source_movie_id in enumerate(movie_ids):

        candidates: list[tuple[int, float, int]] = []

        for distance, target_index in zip(
            distances[source_index],
            neighbor_indices[source_index]
        ):

            target_movie_id = int(movie_ids[target_index])

            if target_movie_id == int(source_movie_id):
                continue

            common = int(
                observed[source_index]
                .multiply(observed[target_index])
                .sum()
            )

            if common < MIN_COMMON_RATERS:
                continue

            raw_similarity = 1.0 - float(distance)

            if not np.isfinite(raw_similarity) or raw_similarity <= 0:
                continue

            weight = min(
                common / SIGNIFICANCE_THRESHOLD,
                1.0
            )

            final_similarity = raw_similarity * weight

            candidates.append(
                (target_movie_id, final_similarity, common)
            )

        candidates.sort(
            key=lambda item: (item[1], item[2]),
            reverse=True
        )

        for rank, (target_movie_id, similarity, common) in enumerate(
            candidates[:FINAL_K],
            start=1
        ):

            rows.append(
                {
                    "movie_id": int(source_movie_id),
                    "similar_movie_id": target_movie_id,
                    "similarity": round(similarity, 6),
                    "common_raters": common,
                    "rank": rank,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:

    validate_inputs()

    movies, ratings = load_data()

    movie_table = build_movie_table(movies, ratings)

    matrix, observed, model_movie_ids = prepare_sparse_matrix(
        ratings
    )

    similarity_table = build_similarity_table(
        matrix,
        observed,
        model_movie_ids
    )

    movie_table.to_csv(MOVIES_OUTPUT, index=False)

    similarity_table.to_csv(
        SIMILARITIES_OUTPUT,
        index=False
    )

    print(f"Movies: {len(movie_table):,} -> {MOVIES_OUTPUT}")
    print(
        f"Similarities: {len(similarity_table):,} "
        f"-> {SIMILARITIES_OUTPUT}"
    )
    print(
        f"Sparse matrix: {matrix.shape}, "
        f"nonzero={matrix.nnz:,}"
    )


if __name__ == "__main__":
    main()
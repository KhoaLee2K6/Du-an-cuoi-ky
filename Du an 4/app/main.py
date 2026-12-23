"""
MovieMatch — single-file complete application.

Deployment Start Command (Render / Railway / Heroku / Fly.io):
    uvicorn appmovie:app --host 0.0.0.0 --port $PORT

The module exposes a module-level ASGI app at `appmovie.app`, so uvicorn can
import it directly without any factory flags.

CLI subcommands (run locally before/after deployment):
    python appmovie.py build    # build data CSVs from MovieLens
    python appmovie.py load     # load CSVs into PostgreSQL
    python appmovie.py setup    # build + load (one-shot)
    python appmovie.py serve    # optional local dev server

Environment variables:
    DATABASE_URL   PostgreSQL connection string
                   default: postgresql+psycopg://postgres:postgres@localhost:5432/moviematch

Data layout:
    Place ml-latest-small/movies.csv and ratings.csv in:
        ./data/ml-latest-small/

Example (first deploy):
    # 1) Put MovieLens data into ./data/ml-latest-small/
    # 2) Build CSVs and load into the platform database:
    python appmovie.py setup
    # 3) Platform Start Command handles the web server automatically:
    #    uvicorn appmovie:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCE_DIR = DATA_DIR / "ml-latest-small"

MOVIES_SOURCE = SOURCE_DIR / "movies.csv"
RATINGS_SOURCE = SOURCE_DIR / "ratings.csv"
MOVIES_READY = DATA_DIR / "movies_ready.csv"
SIMILARITIES_READY = DATA_DIR / "similarities_ready.csv"

# Hyperparameters for the similarity pipeline
MIN_RATINGS_PER_MOVIE = 10      # only movies with >= N ratings enter the model
MIN_COMMON_RATERS = 3           # must share at least this many raters
SIGNIFICANCE_THRESHOLD = 10     # confidence ramp: weight = min(common/10, 1.0)
CANDIDATE_K = 60                # kNN candidates per movie
FINAL_K = 20                    # final recommendations per movie

DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://postgres:postgres@localhost:5432/moviematch"
)


def normalize_database_url(url: str) -> str:
    """Normalize common PostgreSQL URL forms to SQLAlchemy+psycopg3 format."""
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


DATABASE_URL = normalize_database_url(
    os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
)


# ============================================================================
# SCHEMA (embedded SQL)
# ============================================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS movies (
    movie_id       INTEGER PRIMARY KEY,
    title          TEXT NOT NULL,
    genres         TEXT NOT NULL DEFAULT '',
    average_rating REAL NOT NULL DEFAULT 0,
    rating_count   INTEGER NOT NULL DEFAULT 0,
    CHECK (average_rating >= 0 AND average_rating <= 5),
    CHECK (rating_count >= 0)
);

CREATE TABLE IF NOT EXISTS movie_similarities (
    movie_id          INTEGER NOT NULL
        REFERENCES movies(movie_id) ON DELETE CASCADE,
    similar_movie_id  INTEGER NOT NULL
        REFERENCES movies(movie_id) ON DELETE CASCADE,
    similarity        REAL NOT NULL,
    common_raters     SMALLINT NOT NULL,
    rank              SMALLINT NOT NULL,
    PRIMARY KEY (movie_id, similar_movie_id),
    CHECK (movie_id <> similar_movie_id),
    CHECK (similarity >= -1 AND similarity <= 1),
    CHECK (common_raters >= 0),
    CHECK (rank >= 1)
);

CREATE INDEX IF NOT EXISTS idx_movies_lower_title
    ON movies (LOWER(title));

CREATE UNIQUE INDEX IF NOT EXISTS idx_similarity_movie_rank
    ON movie_similarities (movie_id, rank);
"""


# ============================================================================
# PIPELINE 1: BUILD (MovieLens CSVs -> movies_ready.csv + similarities_ready.csv)
# ============================================================================

def build_pipeline() -> None:
    """Run item-item collaborative filtering and write the ready CSVs."""
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors

    for path in (MOVIES_SOURCE, RATINGS_SOURCE):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing source data: {path}\n"
                f"Download ml-latest-small from "
                f"https://grouplens.org/datasets/movielens/"
            )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load sources ---
    movies = pd.read_csv(
        MOVIES_SOURCE,
        usecols=["movieId", "title", "genres"],
        dtype={"movieId": "int32", "title": "string", "genres": "string"},
    )
    ratings = pd.read_csv(
        RATINGS_SOURCE,
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    )

    # --- Build the movies table ---
    stats = (
        ratings.groupby("movieId", as_index=False)["rating"]
        .agg(average_rating="mean", rating_count="count")
    )
    movie_table = movies.merge(stats, on="movieId", how="left")
    movie_table["average_rating"] = (
        movie_table["average_rating"].fillna(0).round(4)
    )
    movie_table["rating_count"] = (
        movie_table["rating_count"].fillna(0).astype("int32")
    )
    movie_table = movie_table.rename(columns={"movieId": "movie_id"})

    # --- Build the sparse (movie x user) matrix, centered per user ---
    counts = ratings.groupby("movieId").size()
    valid_ids = counts[counts >= MIN_RATINGS_PER_MOVIE].index
    filtered = ratings[ratings["movieId"].isin(valid_ids)].copy()

    user_means = filtered.groupby("userId")["rating"].transform("mean")
    filtered["centered"] = (
        filtered["rating"] - user_means
    ).astype("float32")

    movie_codes, movie_ids = pd.factorize(filtered["movieId"], sort=True)
    user_codes, _ = pd.factorize(filtered["userId"], sort=True)

    matrix = csr_matrix(
        (
            filtered["centered"].to_numpy(),
            (movie_codes, user_codes),
        ),
        shape=(len(movie_ids), int(user_codes.max()) + 1),
        dtype=np.float32,
    )

    # Binary matrix used to count common raters between two movies
    observed = csr_matrix(
        (
            np.ones(len(filtered), dtype=np.int16),
            (movie_codes, user_codes),
        ),
        shape=matrix.shape,
        dtype=np.int16,
    )

    movie_ids_array = movie_ids.to_numpy(dtype=np.int32)

    # --- kNN over movie vectors (cosine) ---
    n_neighbors = min(CANDIDATE_K + 1, matrix.shape[0])
    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=n_neighbors,
        n_jobs=-1,
    )
    model.fit(matrix)
    distances, neighbor_indices = model.kneighbors(matrix)

    # --- Filter candidates, apply significance weighting, assign rank ---
    rows: list[dict] = []
    for source_index, source_movie_id in enumerate(movie_ids_array):
        candidates: list[tuple[int, float, int]] = []

        for distance, target_index in zip(
            distances[source_index], neighbor_indices[source_index]
        ):
            target_movie_id = int(movie_ids_array[target_index])
            if target_movie_id == int(source_movie_id):
                continue

            common = int(
                observed[source_index]
                .multiply(observed[target_index])
                .sum()
            )
            if common < MIN_COMMON_RATERS:
                continue

            raw = 1.0 - float(distance)
            if not np.isfinite(raw) or raw <= 0:
                continue

            weight = min(common / SIGNIFICANCE_THRESHOLD, 1.0)
            final_similarity = raw * weight
            candidates.append((target_movie_id, final_similarity, common))

        candidates.sort(key=lambda t: (t[1], t[2]), reverse=True)

        for rank, (target_movie_id, similarity, common) in enumerate(
            candidates[:FINAL_K], start=1
        ):
            rows.append({
                "movie_id": int(source_movie_id),
                "similar_movie_id": target_movie_id,
                "similarity": round(similarity, 6),
                "common_raters": common,
                "rank": rank,
            })

    similarity_table = pd.DataFrame(rows)

    # --- Write outputs ---
    movie_table.to_csv(MOVIES_READY, index=False)
    similarity_table.to_csv(SIMILARITIES_READY, index=False)

    print(f"Movies:       {len(movie_table):,} -> {MOVIES_READY}")
    print(f"Similarities: {len(similarity_table):,} -> {SIMILARITIES_READY}")
    print(f"Sparse matrix: {matrix.shape}, nonzero={matrix.nnz:,}")


# ============================================================================
# PIPELINE 2: LOAD (CSVs -> PostgreSQL via COPY)
# ============================================================================

def load_db() -> None:
    """Load the ready CSVs into PostgreSQL using COPY."""
    import psycopg

    for path in (MOVIES_READY, SIMILARITIES_READY):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing ready data: {path}\n"
                f"Run: python {Path(__file__).name} build"
            )

    # psycopg speaks postgresql://, not postgresql+psycopg://
    pg_url = DATABASE_URL.replace(
        "postgresql+psycopg://", "postgresql://", 1
    )

    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            # Execute schema statements one-by-one (safer than one big execute)
            for statement in SCHEMA_SQL.split(";"):
                statement = statement.strip()
                if statement:
                    cur.execute(statement)

            cur.execute("TRUNCATE movie_similarities, movies;")

            with cur.copy(
                "COPY movies "
                "(movie_id, title, genres, average_rating, rating_count) "
                "FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ) as copy:
                with MOVIES_READY.open("r", encoding="utf-8") as src:
                    while chunk := src.read(1024 * 1024):
                        copy.write(chunk)

            with cur.copy(
                "COPY movie_similarities "
                "(movie_id, similar_movie_id, similarity, "
                "common_raters, rank) "
                "FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ) as copy:
                with SIMILARITIES_READY.open("r", encoding="utf-8") as src:
                    while chunk := src.read(1024 * 1024):
                        copy.write(chunk)

            cur.execute("ANALYZE movies;")
            cur.execute("ANALYZE movie_similarities;")

            cur.execute("SELECT COUNT(*) FROM movies;")
            movie_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM movie_similarities;")
            similarity_count = cur.fetchone()[0]

        conn.commit()

    print(f"Loaded {movie_count:,} movies.")
    print(f"Loaded {similarity_count:,} similarity rows.")


# ============================================================================
# WEB APP FACTORY
# ============================================================================

def create_app():
    """Build the FastAPI app (called once at module import for uvicorn)."""
    from fastapi import Depends, FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse
    from jinja2 import DictLoader, Environment
    from sqlalchemy import (
        CheckConstraint,
        ForeignKey,
        Integer,
        Real,
        SmallInteger,
        Text,
        create_engine,
        text,
    )
    from sqlalchemy.orm import (
        DeclarativeBase,
        Mapped,
        Session,
        mapped_column,
        sessionmaker,
    )

    # ---- DB engine ----
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=2,
        max_overflow=1,
        pool_timeout=10,
        pool_recycle=300,
    )

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    # ---- ORM models (kept for reference; tables are created by load_db) ----
    class Base(DeclarativeBase):
        pass

    class Movie(Base):
        __tablename__ = "movies"
        movie_id: Mapped[int] = mapped_column(Integer, primary_key=True)
        title: Mapped[str] = mapped_column(Text, nullable=False, index=True)
        genres: Mapped[str] = mapped_column(Text, nullable=False, default="")
        average_rating: Mapped[float] = mapped_column(
            Real, nullable=False, default=0
        )
        rating_count: Mapped[int] = mapped_column(
            Integer, nullable=False, default=0
        )

    class MovieSimilarity(Base):
        __tablename__ = "movie_similarities"
        __table_args__ = (
            CheckConstraint("movie_id <> similar_movie_id"),
            CheckConstraint("similarity >= -1 AND similarity <= 1"),
        )
        movie_id: Mapped[int] = mapped_column(
            ForeignKey("movies.movie_id", ondelete="CASCADE"),
            primary_key=True,
        )
        similar_movie_id: Mapped[int] = mapped_column(
            ForeignKey("movies.movie_id", ondelete="CASCADE"),
            primary_key=True,
        )
        similarity: Mapped[float] = mapped_column(Real, nullable=False)
        common_raters: Mapped[int] = mapped_column(
            SmallInteger, nullable=False
        )
        rank: Mapped[int] = mapped_column(SmallInteger, nullable=False)

    # ---- DB dependency ----
    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    # ---- SQL queries ----
    SEARCH_MOVIES = text("""
        SELECT movie_id, title, genres, average_rating, rating_count
        FROM movies
        WHERE LOWER(title) LIKE LOWER(:pattern)
        ORDER BY rating_count DESC, average_rating DESC
        LIMIT :limit
    """)

    GET_MOVIE = text("""
        SELECT movie_id, title, genres, average_rating, rating_count
        FROM movies
        WHERE movie_id = :movie_id
    """)

    GET_SIMILAR_MOVIES = text("""
        SELECT
            m.movie_id, m.title, m.genres,
            m.average_rating, m.rating_count,
            s.similarity, s.common_raters, s.rank
        FROM movie_similarities AS s
        JOIN movies AS m ON m.movie_id = s.similar_movie_id
        WHERE s.movie_id = :movie_id
        ORDER BY s.rank
        LIMIT :limit
    """)

    # ---- Inline templates (Jinja2) ----
    BASE_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{% block title %}MovieMatch{% endblock %}</title>
  <style>
    :root {
      --bg: #f6f7fb; --surface: #fff; --text: #18202a;
      --muted: #667085; --accent: #5b4bdb; --border: #e5e7eb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
      color: var(--text);
      background: var(--bg);
    }
    .site-header {
      display: flex; justify-content: space-between; align-items: center;
      padding: 18px max(20px, calc((100% - 1040px) / 2));
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .brand { color: var(--text); font-weight: 800; text-decoration: none; }
    .docs-link, .back { color: var(--accent); text-decoration: none; }
    .container {
      width: min(1040px, calc(100% - 40px));
      margin: 0 auto; padding: 52px 0;
    }
    .hero, .selected {
      padding: 44px; border-radius: 24px;
      background: #ece9ff; margin-bottom: 34px;
    }
    .eyebrow {
      color: var(--accent); font-weight: 800;
      letter-spacing: .12em; font-size: .78rem;
    }
    h1 { font-size: clamp(2rem, 5vw, 3.6rem); line-height: 1.05; margin: 10px 0 16px; }
    h2 { margin-top: 34px; }
    .search { display: flex; gap: 10px; margin-top: 26px; }
    .search input {
      flex: 1; min-width: 0; padding: 14px 16px;
      border: 1px solid var(--border); border-radius: 12px;
      font-size: 1rem;
    }
    button {
      border: 0; border-radius: 12px; padding: 14px 20px;
      color: #fff; background: var(--accent);
      font-weight: 700; cursor: pointer;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
      gap: 16px;
    }
    .card {
      position: relative; display: block; padding: 22px;
      border: 1px solid var(--border); border-radius: 16px;
      background: var(--surface); color: var(--text);
      text-decoration: none;
      box-shadow: 0 6px 24px rgba(16,24,40,.05);
    }
    .card h3 { margin: 0 0 10px; }
    .card p, .card small { color: var(--muted); }
    .rank {
      position: absolute; right: 16px; top: 16px;
      color: var(--accent); font-weight: 800;
    }
    @media (max-width: 620px) {
      .container { padding-top: 28px; }
      .hero, .selected { padding: 26px; }
      .search { flex-direction: column; }
    }
  </style>
</head>
<body>
  <header class="site-header">
    <a class="brand" href="/">MovieMatch</a>
    <a class="docs-link" href="/docs">API Docs</a>
  </header>
  <main class="container">
    {% block content %}{% endblock %}
  </main>
</body>
</html>
"""

    INDEX_HTML = """{% extends "base.html" %}
{% block title %}Tim phim - MovieMatch{% endblock %}
{% block content %}
<section class="hero">
  <p class="eyebrow">MOVIELENS RECOMMENDER</p>
  <h1>Tim mot bo phim ban thich</h1>
  <p>Chon mot phim de xem cac phim co mau danh gia tuong tu.</p>
  <form class="search" method="get" action="/">
    <input name="q" value="{{ query }}" placeholder="Vi du: Toy Story" required>
    <button type="submit">Tim phim</button>
  </form>
</section>
{% if query %}
<section>
  <h2>Ket qua cho &ldquo;{{ query }}&rdquo;</h2>
  {% if movies %}
    <div class="grid">
      {% for movie in movies %}
      <a class="card" href="/recommendations/{{ movie.movie_id }}">
        <h3>{{ movie.title }}</h3>
        <p>{{ movie.genres | replace('|', ' / ') }}</p>
        <small>
          {{ "%.2f" | format(movie.average_rating) }}/5 /
          {{ movie.rating_count }} luot
        </small>
      </a>
      {% endfor %}
    </div>
  {% else %}
    <p>Khong tim thay phim phu hop.</p>
  {% endif %}
</section>
{% endif %}
{% endblock %}
"""

    RECOMMENDATIONS_HTML = """{% extends "base.html" %}
{% block title %}Goi y cho {{ movie.title }}{% endblock %}
{% block content %}
<a class="back" href="/">&larr; Tim phim khac</a>
<section class="selected">
  <p class="eyebrow">PHIM DA CHON</p>
  <h1>{{ movie.title }}</h1>
  <p>{{ movie.genres | replace('|', ' / ') }}</p>
</section>
<h2>Phim tuong tu</h2>
{% if recommendations %}
  <div class="grid">
    {% for item in recommendations %}
    <article class="card">
      <span class="rank">#{{ item.rank }}</span>
      <h3>{{ item.title }}</h3>
      <p>{{ item.genres | replace('|', ' / ') }}</p>
      <small>
        Tuong dong {{ "%.3f" | format(item.similarity) }} /
        {{ item.common_raters }} nguoi danh gia chung /
        {{ "%.2f" | format(item.average_rating) }}/5
      </small>
    </article>
    {% endfor %}
  </div>
{% else %}
  <p>Phim nay chua co du du lieu de tao goi y dang tin cay.</p>
{% endif %}
{% endblock %}
"""

    env = Environment(
        loader=DictLoader({
            "base.html": BASE_HTML,
            "index.html": INDEX_HTML,
            "recommendations.html": RECOMMENDATIONS_HTML,
        }),
        autoescape=True,
    )

    # ---- FastAPI app ----
    app = FastAPI(
        title="MovieMatch",
        description=(
            "He thong goi y phim MovieLens theo "
            "item-item collaborative filtering."
        ),
        version="1.0.0",
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home(
        q: str = Query(default="", max_length=100),
        db: Session = Depends(get_db),
    ):
        movies = []
        clean_query = q.strip()
        if clean_query:
            rows = db.execute(
                SEARCH_MOVIES,
                {"pattern": f"%{clean_query}%", "limit": 20},
            ).mappings().all()
            movies = [dict(row) for row in rows]

        html = env.get_template("index.html").render(
            query=clean_query,
            movies=movies,
        )
        return HTMLResponse(html)

    @app.get(
        "/recommendations/{movie_id}",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    def recommendation_page(
        movie_id: int,
        db: Session = Depends(get_db),
    ):
        movie = db.execute(
            GET_MOVIE, {"movie_id": movie_id}
        ).mappings().first()
        if movie is None:
            raise HTTPException(
                status_code=404, detail="Khong tim thay phim."
            )

        recommendations = [
            dict(row)
            for row in db.execute(
                GET_SIMILAR_MOVIES,
                {"movie_id": movie_id, "limit": 20},
            ).mappings().all()
        ]

        html = env.get_template("recommendations.html").render(
            movie=dict(movie),
            recommendations=recommendations,
        )
        return HTMLResponse(html)

    @app.get("/api/movies", tags=["Movies"])
    def search_movies_api(
        q: str = Query(min_length=1, max_length=100),
        limit: int = Query(default=10, ge=1, le=50),
        db: Session = Depends(get_db),
    ):
        rows = db.execute(
            SEARCH_MOVIES,
            {"pattern": f"%{q.strip()}%", "limit": limit},
        ).mappings().all()
        return [dict(row) for row in rows]

    @app.get(
        "/api/movies/{movie_id}/similar",
        tags=["Recommendations"],
    )
    def similar_movies_api(
        movie_id: int,
        limit: int = Query(default=20, ge=1, le=20),
        db: Session = Depends(get_db),
    ):
        movie = db.execute(
            GET_MOVIE, {"movie_id": movie_id}
        ).mappings().first()
        if movie is None:
            raise HTTPException(
                status_code=404, detail="Khong tim thay phim."
            )

        rows = [
            dict(row)
            for row in db.execute(
                GET_SIMILAR_MOVIES,
                {"movie_id": movie_id, "limit": limit},
            ).mappings().all()
        ]
        return {"movie": dict(movie), "recommendations": rows}

    @app.get("/health", include_in_schema=False)
    def health(db: Session = Depends(get_db)):
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}

    return app


# ============================================================================
# MODULE-LEVEL ASGI APP — for: uvicorn appmovie:app --host 0.0.0.0 --port $PORT
# ============================================================================

app = create_app()


# ============================================================================
# CLI ENTRYPOINT
# ============================================================================

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"

    if cmd == "build":
        build_pipeline()
    elif cmd == "load":
        load_db()
    elif cmd == "setup":
        build_pipeline()
        load_db()
    elif cmd == "serve":
        # Local dev convenience. In production, the platform's Start Command
        # should be:  uvicorn appmovie:app --host 0.0.0.0 --port $PORT
        import uvicorn
        port = int(os.getenv("PORT", "8000"))
        print(f"MovieMatch running at http://localhost:{port}")
        print(f"API docs at        http://localhost:{port}/docs")
        uvicorn.run("appmovie:app", host="0.0.0.0", port=port, reload=False)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
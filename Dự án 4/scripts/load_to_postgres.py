import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SCHEMA_FILE = ROOT / "scripts" / "schema.sql"
MOVIES_FILE = DATA_DIR / "movies_ready.csv"
SIMILARITIES_FILE = DATA_DIR / "similarities_ready.csv"


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")

    if not url:
        raise RuntimeError(
            "Bien moi truong DATABASE_URL chua duoc khai bao."
        )

    # psycopg nhan postgresql://; bo dialect suffix neu dung local SQLAlchemy URL.
    return url.replace(
        "postgresql+psycopg://",
        "postgresql://",
        1
    )


def copy_file(cursor, sql: str, file_path: Path) -> None:

    with cursor.copy(sql) as copy:
        with file_path.open("r", encoding="utf-8") as source:

            while chunk := source.read(1024 * 1024):
                copy.write(chunk)


def main() -> None:

    for path in (SCHEMA_FILE, MOVIES_FILE, SIMILARITIES_FILE):

        if not path.exists():
            raise FileNotFoundError(
                f"Khong tim thay: {path}"
            )

    with psycopg.connect(get_database_url()) as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                SCHEMA_FILE.read_text(encoding="utf-8")
            )

            # Xoa bang con truoc, bang cha sau.
            cursor.execute(
                "TRUNCATE movie_similarities, movies;"
            )

            copy_file(
                cursor,
                """
                COPY movies (
                    movie_id, title, genres,
                    average_rating, rating_count
                ) FROM STDIN WITH (FORMAT CSV, HEADER TRUE)
                """,
                MOVIES_FILE,
            )

            copy_file(
                cursor,
                """
                COPY movie_similarities (
                    movie_id, similar_movie_id, similarity,
                    common_raters, rank
                ) FROM STDIN WITH (FORMAT CSV, HEADER TRUE)
                """,
                SIMILARITIES_FILE,
            )

            cursor.execute("ANALYZE movies;")
            cursor.execute("ANALYZE movie_similarities;")

            cursor.execute("SELECT COUNT(*) FROM movies;")
            movie_count = cursor.fetchone()[0]

            cursor.execute(
                "SELECT COUNT(*) FROM movie_similarities;"
            )
            similarity_count = cursor.fetchone()[0]

        connection.commit()

    print(f"Da nap {movie_count:,} phim.")
    print(f"Da nap {similarity_count:,} quan he goi y.")


if __name__ == "__main__":
    main()
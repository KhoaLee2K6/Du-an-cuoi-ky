from sqlalchemy import text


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
        m.movie_id,
        m.title,
        m.genres,
        m.average_rating,
        m.rating_count,
        s.similarity,
        s.common_raters,
        s.rank
    FROM movie_similarities AS s
    JOIN movies AS m ON m.movie_id = s.similar_movie_id
    WHERE s.movie_id = :movie_id
    ORDER BY s.rank
    LIMIT :limit
""")
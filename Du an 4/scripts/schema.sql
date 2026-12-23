BEGIN;
2
3 CREATE TABLE IF NOT EXISTS movies (
4 movie_id INTEGER PRIMARY KEY,
5 title TEXT NOT NULL,
6 genres TEXT NOT NULL DEFAULT ’’,
7 average_rating REAL NOT NULL DEFAULT 0,
8 rating_count INTEGER NOT NULL DEFAULT 0,
9 CHECK (average_rating >= 0 AND average_rating <= 5),
10 CHECK (rating_count >= 0)
11 );
12
13 CREATE TABLE IF NOT EXISTS movie_similarities (
14 movie_id INTEGER NOT NULL
15 REFERENCES movies(movie_id) ON DELETE CASCADE,
16 similar_movie_id INTEGER NOT NULL
17 REFERENCES movies(movie_id) ON DELETE CASCADE,
18 similarity REAL NOT NULL,
19 common_raters SMALLINT NOT NULL,
20 rank SMALLINT NOT NULL,
21 PRIMARY KEY (movie_id, similar_movie_id),
22 CHECK (movie_id <> similar_movie_id),
23 CHECK (similarity >= -1 AND similarity <= 1),
24 CHECK (common_raters >= 0),
25 CHECK (rank >= 1)
26 );
27
28 CREATE INDEX IF NOT EXISTS idx_movies_lower_title
29 ON movies (LOWER(title));
30
31 CREATE UNIQUE INDEX IF NOT EXISTS idx_similarity_movie_rank
32 ON movie_similarities (movie_id, rank);
33
34 COMMIT;


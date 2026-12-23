"""
KRYZON — MovieMatch (single-file complete application) — v4
- 12 thể loại (multi-assignment cho 11 nhóm + Documentary & Other là leftover)
- Bắt buộc Đăng ký → Đăng nhập → mới vào web
- KHÔNG dùng ảnh poster — thay bằng Identity Card (6 yếu tố nhận diện)
- Nút chuyển giao diện Sáng/Tối (lưu localStorage)
"""

import base64
import csv
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sys
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

# ============================================================================
# ENV LOADING
# ============================================================================
if not os.getenv("RENDER"):
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

# ============================================================================
# CONFIGURATION
# ============================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def find_source_dir() -> Path:
    for p in (DATA_DIR / "ml-latest-small", ROOT / "ml-latest-small", DATA_DIR, ROOT):
        if (p / "movies.csv").exists() and (p / "ratings.csv").exists():
            return p
    return DATA_DIR / "ml-latest-small"


SOURCE_DIR = find_source_dir()
MOVIES_SOURCE = SOURCE_DIR / "movies.csv"
RATINGS_SOURCE = SOURCE_DIR / "ratings.csv"
LINKS_SOURCE = SOURCE_DIR / "links.csv"
TAGS_SOURCE = SOURCE_DIR / "tags.csv"

MOVIES_READY = DATA_DIR / "movies_ready.csv"
SIMILARITIES_READY = DATA_DIR / "similarities_ready.csv"
LINKS_READY = DATA_DIR / "links_ready.csv"
TAGS_READY = DATA_DIR / "tags_ready.csv"

MIN_RATINGS_PER_MOVIE = 10
MIN_COMMON_RATERS = 3
SIGNIFICANCE_THRESHOLD = 10
CANDIDATE_K = 60
FINAL_K = 20
MAX_TAGS_PER_MOVIE = 15
MIN_DB_MOVIES = 9000

DEFAULT_DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/moviematch"
RENDER_DATABASE_URL_FALLBACK = (
    "postgresql+psycopg://moviematch_htgl_user:"
    "rleNhRmd7K5hUf7P5EVOsAvQleR46dNA@"
    "dpg-dckvf4bl550s73fpvsgg-a/moviematch_htgl"
)

RUNTIME_BY_ID = {
    122912: 149, 2571: 136, 58559: 152, 79132: 148, 109487: 169,
    296: 154, 858: 175, 260: 121, 1: 81, 2959: 139, 356: 142, 318: 142,
    1198: 115, 1214: 117, 589: 137, 1036: 127,
}

SYNOPSIS_BY_ID = {
    122912: "With the Avengers and their allies having protected the world from threats too large for any one hero to handle, a new danger emerges from the cosmic shadows: Thanos.",
    2571: "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.",
    58559: "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
    79132: "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
    109487: "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
    296: "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.",
    858: "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.",
    260: "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee and two droids to save the galaxy from the Empire's world-destroying battle station.",
    1: "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's bedroom.",
}

GENRE_VN = {
    "Action": "Hành động", "Adventure": "Phiêu lưu", "Animation": "Hoạt hình",
    "Children": "Gia đình / Thiếu nhi", "Comedy": "Hài hước", "Crime": "Hình sự",
    "Documentary": "Tài liệu", "Drama": "Chính kịch", "Fantasy": "Giả tưởng",
    "Film-Noir": "Phim đen", "Horror": "Kinh dị", "IMAX": "IMAX",
    "Musical": "Âm nhạc", "Mystery": "Bí ẩn", "Romance": "Tình cảm",
    "Sci-Fi": "Khoa học viễn tưởng", "Thriller": "Ly kỳ / Giật gân",
    "War": "Chiến tranh", "Western": "Cao bồi / Viễn Tây",
    "(no genres listed)": "Chưa phân loại",
}

GENRE_CATEGORIES = [
    {"slug": "drama", "name": "Drama", "vn": "Chính kịch", "match": {"Drama"}},
    {"slug": "comedy", "name": "Comedy", "vn": "Hài hước", "match": {"Comedy"}},
    {"slug": "thriller-mystery", "name": "Thriller – Mystery", "vn": "Giật gân, bí ẩn",
     "match": {"Thriller", "Mystery"}},
    {"slug": "action", "name": "Action", "vn": "Hành động", "match": {"Action"}},
    {"slug": "romance", "name": "Romance", "vn": "Tình cảm", "match": {"Romance"}},
    {"slug": "adventure", "name": "Adventure", "vn": "Phiêu lưu", "match": {"Adventure"}},
    {"slug": "crime", "name": "Crime", "vn": "Hình sự", "match": {"Crime"}},
    {"slug": "sci-fi", "name": "Sci-Fi", "vn": "Khoa học viễn tưởng", "match": {"Sci-Fi"}},
    {"slug": "horror", "name": "Horror", "vn": "Kinh dị", "match": {"Horror"}},
    {"slug": "animation-children", "name": "Animation – Children", "vn": "Hoạt hình, thiếu nhi",
     "match": {"Animation", "Children"}},
    {"slug": "fantasy", "name": "Fantasy", "vn": "Giả tưởng", "match": {"Fantasy"}},
    {"slug": "documentary-other", "name": "Documentary & Other",
     "vn": "Tài liệu và thể loại khác", "match": None},
]

ALL_MATCHED_RAW_GENRES = set()
for _cat in GENRE_CATEGORIES[:-1]:
    ALL_MATCHED_RAW_GENRES |= _cat["match"]
ALL_OTHER_RAW_GENRES = sorted(set(GENRE_VN.keys()) - ALL_MATCHED_RAW_GENRES)
CATEGORY_BY_SLUG = {c["slug"]: c for c in GENRE_CATEGORIES}

RUNTIME = {
    "db_connected": False, "db_ready": False, "db_similarities_ready": False,
    "store": None, "genres_cache": None, "csv_movie_count": 0,
}

USER_STORE_FILE = DATA_DIR / "user_store.json"
_user_file_lock = threading.Lock()
SESSION_SECRET = os.getenv("SESSION_SECRET", "kryzon-purple-cinema-secret").encode("utf-8")


def normalize_database_url(url: str) -> str:
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def resolve_database_url() -> str:
    env_url = (os.getenv("DATABASE_URL") or "").strip()
    if env_url:
        return normalize_database_url(env_url)
    if os.getenv("RENDER"):
        print("[MovieMatch] WARN: DATABASE_URL not set on Render; using embedded URL.")
        return normalize_database_url(RENDER_DATABASE_URL_FALLBACK)
    return normalize_database_url(DEFAULT_DATABASE_URL)


DATABASE_URL = resolve_database_url()

# ============================================================================
# HELPERS
# ============================================================================

def parse_year(title: str) -> int:
    if not title:
        return 0
    m = re.search(r"\((\d{4})\)\s*$", title.strip())
    if m:
        return int(m.group(1))
    m2 = re.search(r"\((\d{4})\)", title)
    return int(m2.group(1)) if m2 else 0


def clean_title(title: str) -> str:
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", (title or "").strip()).strip()
    for suffix, prefix in ((", The", "The "), (", A", "A "), (", An", "An ")):
        if t.endswith(suffix):
            t = prefix + t[: -len(suffix)].strip()
            break
    return t


def split_hero_title(title: str) -> tuple:
    t = clean_title(title)
    if ":" in t:
        a, b = t.split(":", 1)
        return a.strip(), b.strip()
    words = t.split()
    if len(words) <= 1:
        return t, ""
    if len(words) == 2:
        return words[0], words[1]
    if words[0].lower() == "avengers":
        return words[0], " ".join(words[1:])
    return " ".join(words[:2]), " ".join(words[2:])


def format_duration(minutes: int) -> str:
    h = minutes // 60
    m = minutes % 60
    return f"{h}H {m:02d}M" if h else f"{m}M"


def get_runtime_minutes(movie_id: int) -> int:
    if int(movie_id) in RUNTIME_BY_ID:
        return RUNTIME_BY_ID[int(movie_id)]
    return 95 + (int(movie_id) * 7) % 55


def get_movie_category_slugs(genres_list: list) -> set:
    matched = set()
    for c in GENRE_CATEGORIES[:-1]:
        if any(g in c["match"] for g in genres_list):
            matched.add(c["slug"])
    if matched:
        return matched
    return {GENRE_CATEGORIES[-1]["slug"]}


def get_movie_categories(genres_list: list) -> list:
    slugs = get_movie_category_slugs(genres_list)
    return [c for c in GENRE_CATEGORIES if c["slug"] in slugs]


POSTER_PALETTES = [
    ("#7C3AED", "#312E81", "#A78BFA"),
    ("#312E81", "#7C3AED", "#C4B5FD"),
    ("#5B21B6", "#1E1B4B", "#A78BFA"),
    ("#4C1D95", "#312E81", "#DDD6FE"),
    ("#6D28D9", "#2E1065", "#A78BFA"),
    ("#4338CA", "#1E1B4B", "#C4B5FD"),
    ("#7E22CE", "#312E81", "#E9D5FF"),
    ("#312E81", "#4C1D95", "#A78BFA"),
]


def decorate_movie(d: dict) -> dict:
    title = d.get("title") or ""
    d["title"] = title
    d["clean_title"] = clean_title(title) or title or "Untitled"
    d["year"] = parse_year(title)
    genres = d.get("genres") or ""
    d["genres"] = genres
    g_list = [g for g in genres.split("|") if g]
    d["genres_list"] = g_list
    d["genres_vn"] = [GENRE_VN.get(g, g) for g in g_list] or ["Chưa phân loại"]
    d["categories"] = get_movie_categories(g_list)
    d["category_names"] = [c["name"] for c in d["categories"]]
    d["category_vns"] = [c["vn"] for c in d["categories"]]

    avg = float(d.get("average_rating") or 0)
    d["average_rating"] = avg
    d["rating10"] = round(avg * 2, 1) if avg > 0 else 0.0
    d["rating_count"] = int(float(d.get("rating_count") or 0))

    mid = int(d.get("movie_id") or 0)
    p_bg1, p_bg2, p_accent = POSTER_PALETTES[mid % len(POSTER_PALETTES)]
    d["poster_bg1"] = p_bg1
    d["poster_bg2"] = p_bg2
    d["poster_accent"] = p_accent

    d["duration_minutes"] = get_runtime_minutes(mid)
    d["duration_label"] = format_duration(d["duration_minutes"])

    d["synopsis"] = SYNOPSIS_BY_ID.get(mid) or (
        f"{d['clean_title']} ({d['year'] or 'N/A'}) là phim "
        f"{', '.join(d['genres_vn'])}, đạt "
        f"{avg:.2f}/5 từ {d['rating_count']:,} lượt đánh giá trên MovieLens."
    )
    d.setdefault("tags", [])
    d.setdefault("imdb_id", None)
    d.setdefault("tmdb_id", None)

    words = [w for w in re.findall(r"[A-Za-z0-9]+", d["clean_title"]) if w]
    d["poster_initials"] = "".join(w[0].upper() for w in words[:2]) or "K"
    d["primary_genre_vn"] = d["genres_vn"][0] if d["genres_vn"] else "Phim"

    d["identity_id"] = f"#{mid}"
    d["identity_id_padded"] = f"{mid:06d}"

    tags_list = [t for t in (d.get("tags") or []) if t]
    if tags_list:
        keywords = tags_list[:4]
    else:
        title_words = [w.lower() for w in words if len(w) >= 3][:4]
        keywords = title_words or [g.lower() for g in g_list[:4]]
    d["identity_keywords"] = keywords

    rc = d["rating_count"]
    d["identity_behavior"] = f"{rc:,} lượt đánh giá" if rc > 0 else "Chưa có đánh giá"
    d["identity_behavior_short"] = f"{rc:,} lượt" if rc > 0 else "0 lượt"

    return d


def enrich_fallback_movie(store: dict, movie_id: int):
    m = store["movies"].get(int(movie_id))
    if not m:
        return None
    link = store["links"].get(int(movie_id)) or {}
    d = {
        "movie_id": int(movie_id),
        "title": m.get("title") or "",
        "genres": m.get("genres") or "",
        "average_rating": m.get("average_rating") or 0,
        "rating_count": m.get("rating_count") or 0,
        "imdb_id": link.get("imdb_id"),
        "tmdb_id": link.get("tmdb_id"),
        "tags": store["tags"].get(int(movie_id), []),
    }
    return decorate_movie(d)


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                             salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, hexhash = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                 salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), hexhash)
    except Exception:
        return False


def make_session_token(user_id: int, username: str) -> str:
    payload = f"{user_id}:{username}"
    sig = hmac.new(SESSION_SECRET, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    raw = f"{payload}:{sig}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def parse_session_token(token: str):
    try:
        pad = "=" * (-len(token) % 4)
        raw = base64.urlsafe_b64decode(token + pad).decode("utf-8")
        user_id_s, username, sig = raw.rsplit(":", 2)
        payload = f"{user_id_s}:{username}"
        expected = hmac.new(SESSION_SECRET, payload.encode("utf-8"),
                            hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        return {"user_id": int(user_id_s), "username": username}
    except Exception:
        return None


# ============================================================================
# FILE USER STORE
# ============================================================================

def _read_user_store_unlocked() -> dict:
    if USER_STORE_FILE.exists():
        try:
            data = json.loads(USER_STORE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("next_user_id", 1)
                data.setdefault("users", {})
                data.setdefault("favorites", {})
                return data
        except Exception:
            pass
    return {"next_user_id": 1, "users": {}, "favorites": {}}


def _write_user_store_unlocked(data: dict) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = USER_STORE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(USER_STORE_FILE)
    except Exception as exc:
        print(f"[MovieMatch] WARN: save user store failed: {exc}")


def file_create_user(username: str, password_hash: str):
    with _user_file_lock:
        data = _read_user_store_unlocked()
        key = username.strip().lower()
        if key in data["users"]:
            return None, "Tên đăng nhập đã tồn tại."
        uid = int(data.get("next_user_id", 1))
        data["next_user_id"] = uid + 1
        user = {"user_id": uid, "username": username.strip(),
                "password_hash": password_hash,
                "created_at": datetime.utcnow().strftime("%Y-%m-%d")}
        data["users"][key] = user
        data["favorites"].setdefault(key, [])
        _write_user_store_unlocked(data)
        return dict(user), None


def file_get_user_by_username(username: str):
    with _user_file_lock:
        data = _read_user_store_unlocked()
        u = data["users"].get(username.strip().lower())
        return dict(u) if u else None


def file_get_user_by_id(user_id: int):
    with _user_file_lock:
        data = _read_user_store_unlocked()
        for u in data["users"].values():
            if int(u.get("user_id", -1)) == int(user_id):
                return dict(u)
        return None


def file_change_password(user_id: int, new_hash: str) -> bool:
    with _user_file_lock:
        data = _read_user_store_unlocked()
        for u in data["users"].values():
            if int(u.get("user_id", -1)) == int(user_id):
                u["password_hash"] = new_hash
                _write_user_store_unlocked(data)
                return True
        return False


def file_delete_user(user_id: int) -> bool:
    with _user_file_lock:
        data = _read_user_store_unlocked()
        target_key = next((k for k, u in data["users"].items()
                          if int(u.get("user_id", -1)) == int(user_id)), None)
        if not target_key:
            return False
        data["users"].pop(target_key, None)
        data["favorites"].pop(target_key, None)
        _write_user_store_unlocked(data)
        return True


def file_get_favorites(username: str) -> list:
    with _user_file_lock:
        data = _read_user_store_unlocked()
        return [int(x) for x in data["favorites"].get(username.strip().lower(), [])]


def file_toggle_favorite(user_id: int, username: str, movie_id: int):
    with _user_file_lock:
        data = _read_user_store_unlocked()
        key = username.strip().lower()
        if key not in data["users"]:
            return False, 0
        favs = [int(x) for x in data["favorites"].get(key, [])]
        mid = int(movie_id)
        if mid in favs:
            favs = [x for x in favs if x != mid]
            favorited = False
        else:
            favs.append(mid)
            favorited = True
        data["favorites"][key] = favs
        _write_user_store_unlocked(data)
        return favorited, len(favs)


# ============================================================================
# SCHEMA
# ============================================================================
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS movies (
    movie_id       INTEGER PRIMARY KEY,
    title          TEXT NOT NULL,
    genres         TEXT NOT NULL DEFAULT '',
    average_rating FLOAT NOT NULL DEFAULT 0,
    rating_count   INTEGER NOT NULL DEFAULT 0,
    CHECK (average_rating >= 0 AND average_rating <= 5),
    CHECK (rating_count >= 0)
);
CREATE TABLE IF NOT EXISTS movie_links (
    movie_id INTEGER PRIMARY KEY REFERENCES movies(movie_id) ON DELETE CASCADE,
    imdb_id  TEXT,
    tmdb_id  INTEGER
);
CREATE TABLE IF NOT EXISTS movie_tags (
    movie_id  INTEGER NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    tag       TEXT NOT NULL,
    tag_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (movie_id, tag),
    CHECK (tag_count >= 1)
);
CREATE TABLE IF NOT EXISTS movie_similarities (
    movie_id          INTEGER NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    similar_movie_id  INTEGER NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    similarity        FLOAT NOT NULL,
    common_raters     SMALLINT NOT NULL,
    rank              SMALLINT NOT NULL,
    PRIMARY KEY (movie_id, similar_movie_id),
    CHECK (movie_id <> similar_movie_id),
    CHECK (similarity >= -1 AND similarity <= 1),
    CHECK (common_raters >= 0),
    CHECK (rank >= 1)
);
CREATE TABLE IF NOT EXISTS app_users (
    user_id       SERIAL PRIMARY KEY,
    username      TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS user_favorites (
    user_id    INTEGER NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
    movie_id   INTEGER NOT NULL REFERENCES movies(movie_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX IF NOT EXISTS idx_movies_lower_title ON movies (LOWER(title));
CREATE UNIQUE INDEX IF NOT EXISTS idx_similarity_movie_rank
    ON movie_similarities (movie_id, rank);
CREATE INDEX IF NOT EXISTS idx_tags_movie_count ON movie_tags (movie_id, tag_count DESC);
CREATE INDEX IF NOT EXISTS idx_user_favorites_user ON user_favorites (user_id);
"""

# ============================================================================
# BUILD / LOAD
# ============================================================================

def build_pipeline() -> None:
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix
    from sklearn.neighbors import NearestNeighbors

    for path in (MOVIES_SOURCE, RATINGS_SOURCE, LINKS_SOURCE, TAGS_SOURCE):
        if not path.exists():
            raise FileNotFoundError(f"Missing source data: {path}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    movies = pd.read_csv(MOVIES_SOURCE, usecols=["movieId", "title", "genres"],
                         dtype={"movieId": "int32", "title": "string", "genres": "string"})
    ratings = pd.read_csv(RATINGS_SOURCE, usecols=["userId", "movieId", "rating"],
                          dtype={"userId": "int32", "movieId": "int32", "rating": "float32"})
    links = pd.read_csv(LINKS_SOURCE, usecols=["movieId", "imdbId", "tmdbId"],
                        dtype={"movieId": "int32", "imdbId": "string", "tmdbId": "Int64"}
                        ).rename(columns={"movieId": "movie_id", "imdbId": "imdb_id",
                                          "tmdbId": "tmdb_id"})
    tags = pd.read_csv(TAGS_SOURCE, usecols=["movieId", "tag"],
                       dtype={"movieId": "int32", "tag": "string"}
                       ).rename(columns={"movieId": "movie_id"})
    tags = tags.dropna(subset=["tag"])
    tags = tags[tags["tag"].str.len() > 0].copy()

    stats = ratings.groupby("movieId", as_index=False)["rating"].agg(
        average_rating="mean", rating_count="count")
    movie_table = movies.merge(stats, on="movieId", how="left")
    movie_table["average_rating"] = movie_table["average_rating"].fillna(0).round(4)
    movie_table["rating_count"] = movie_table["rating_count"].fillna(0).astype("int32")
    movie_table = movie_table.rename(columns={"movieId": "movie_id"})

    valid_movie_ids = set(movie_table["movie_id"].tolist())
    links = links[links["movie_id"].isin(valid_movie_ids)].copy()
    links["imdb_id"] = links["imdb_id"].where(
        links["imdb_id"].notna() & (links["imdb_id"] != ""), other=None)
    links = links.reset_index(drop=True)

    tags = tags[tags["movie_id"].isin(valid_movie_ids)].copy()
    tags_agg = tags.groupby(["movie_id", "tag"], as_index=False).size().rename(
        columns={"size": "tag_count"})
    tags_agg = tags_agg.sort_values(["movie_id", "tag_count"], ascending=[True, False])
    tags_agg = tags_agg.groupby("movie_id", group_keys=False).head(MAX_TAGS_PER_MOVIE)
    tags_agg = tags_agg.reset_index(drop=True)

    counts = ratings.groupby("movieId").size()
    valid_ids = counts[counts >= MIN_RATINGS_PER_MOVIE].index
    filtered = ratings[ratings["movieId"].isin(valid_ids)].copy()
    user_means = filtered.groupby("userId")["rating"].transform("mean")
    filtered["centered"] = (filtered["rating"] - user_means).astype("float32")

    movie_codes, movie_ids = pd.factorize(filtered["movieId"], sort=True)
    user_codes, _ = pd.factorize(filtered["userId"], sort=True)

    matrix = csr_matrix((filtered["centered"].to_numpy(), (movie_codes, user_codes)),
                        shape=(len(movie_ids), int(user_codes.max()) + 1),
                        dtype=np.float32)
    observed = csr_matrix((np.ones(len(filtered), dtype=np.int16), (movie_codes, user_codes)),
                          shape=matrix.shape, dtype=np.int16)
    movie_ids_array = movie_ids.to_numpy(dtype=np.int32)

    n_neighbors = min(CANDIDATE_K + 1, matrix.shape[0])
    model = NearestNeighbors(metric="cosine", algorithm="brute",
                             n_neighbors=n_neighbors, n_jobs=-1)
    model.fit(matrix)
    distances, neighbor_indices = model.kneighbors(matrix)

    rows = []
    for source_index, source_movie_id in enumerate(movie_ids_array):
        candidates = []
        for distance, target_index in zip(distances[source_index],
                                          neighbor_indices[source_index]):
            target_movie_id = int(movie_ids_array[target_index])
            if target_movie_id == int(source_movie_id):
                continue
            common = int(observed[source_index].multiply(observed[target_index]).sum())
            if common < MIN_COMMON_RATERS:
                continue
            raw = 1.0 - float(distance)
            if not np.isfinite(raw) or raw <= 0:
                continue
            weight = min(common / SIGNIFICANCE_THRESHOLD, 1.0)
            candidates.append((target_movie_id, raw * weight, common))
        candidates.sort(key=lambda t: (t[1], t[2]), reverse=True)
        for rank, (target_movie_id, similarity, common) in enumerate(
                candidates[:FINAL_K], start=1):
            rows.append({"movie_id": int(source_movie_id),
                         "similar_movie_id": target_movie_id,
                         "similarity": round(similarity, 6),
                         "common_raters": common, "rank": rank})

    similarity_table = pd.DataFrame(rows)
    movie_table.to_csv(MOVIES_READY, index=False)
    similarity_table.to_csv(SIMILARITIES_READY, index=False)
    links.to_csv(LINKS_READY, index=False)
    tags_agg.to_csv(TAGS_READY, index=False)
    print(f"Movies: {len(movie_table):,}")


def load_db() -> None:
    import psycopg
    for path in (MOVIES_READY, SIMILARITIES_READY, LINKS_READY, TAGS_READY):
        if not path.exists():
            raise FileNotFoundError(f"Missing ready data: {path}")
    pg_url = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://", 1)
    with psycopg.connect(pg_url) as conn:
        with conn.cursor() as cur:
            for statement in SCHEMA_SQL.split(";"):
                statement = statement.strip()
                if statement:
                    cur.execute(statement)
            cur.execute("TRUNCATE user_favorites, movie_tags, movie_links, "
                        "movie_similarities, movies;")
            for table, fname in (("movies", MOVIES_READY),
                                 ("movie_links", LINKS_READY),
                                 ("movie_tags", TAGS_READY),
                                 ("movie_similarities", SIMILARITIES_READY)):
                cols = {
                    "movies": "(movie_id, title, genres, average_rating, rating_count)",
                    "movie_links": "(movie_id, imdb_id, tmdb_id)",
                    "movie_tags": "(movie_id, tag, tag_count)",
                    "movie_similarities": "(movie_id, similar_movie_id, similarity, common_raters, rank)",
                }[table]
                with cur.copy(f"COPY {table} {cols} FROM STDIN WITH (FORMAT CSV, HEADER TRUE)") as copy:
                    with open(fname, "r", encoding="utf-8") as src:
                        while chunk := src.read(1024 * 1024):
                            copy.write(chunk)
            for t in ("movies", "movie_links", "movie_tags", "movie_similarities"):
                cur.execute(f"ANALYZE {t};")
        conn.commit()
    print("Loaded to DB.")

# ============================================================================
# LAZY SIMILARITY + FALLBACK STORE
# ============================================================================

def lazy_similar_for_movie(store: dict, movie_id: int, limit: int = 20) -> list:
    movie_id = int(movie_id)
    cached = store["similarities"].get(movie_id)
    if cached:
        return cached[:limit]
    rd = store.get("rating_data")
    if not rd:
        return []
    valid = rd["valid_movies"]
    if movie_id not in valid:
        return []
    cm = rd["centered_by_movie"].get(movie_id)
    if not cm:
        return []
    uc, norms = rd["user_centered"], rd["norms"]
    n1 = norms.get(movie_id, 0.0)
    if n1 <= 0:
        return []

    dot, common = defaultdict(float), defaultdict(int)
    for uid, r_c in cm.items():
        umap = uc.get(uid)
        if not umap:
            continue
        for other_mid, other_c in umap.items():
            if other_mid == movie_id or other_mid not in valid:
                continue
            dot[other_mid] += r_c * other_c
            common[other_mid] += 1

    candidates = []
    for other_mid, dval in dot.items():
        c = common[other_mid]
        if c < MIN_COMMON_RATERS:
            continue
        n2 = norms.get(other_mid, 0.0)
        if n2 <= 0:
            continue
        cos = dval / (n1 * n2)
        if not math.isfinite(cos):
            continue
        final = cos * min(c / SIGNIFICANCE_THRESHOLD, 1.0)
        if final <= 0:
            continue
        candidates.append((int(other_mid), float(final), int(c)))
    candidates.sort(key=lambda t: (t[1], t[2]), reverse=True)
    rows = [{"movie_id": om, "similar_movie_id": om, "similarity": round(sim, 6),
             "common_raters": c, "rank": rank}
            for rank, (om, sim, c) in enumerate(candidates[:limit], start=1)]
    store["similarities"][movie_id] = rows
    return rows


def _prepare_movie_metadata(movies_by_id: dict) -> None:
    for m in movies_by_id.values():
        title = m.get("title") or ""
        m["_title_lower"] = title.lower()
        m["_year"] = parse_year(title)
        m["_clean_title"] = clean_title(title)
        g_list = [g for g in (m.get("genres") or "").split("|") if g]
        m["_genres_list"] = g_list
        m["_category_slugs"] = get_movie_category_slugs(g_list)


def _load_ratings_data_into_store(store: dict) -> None:
    if not RATINGS_SOURCE.exists():
        return
    user_ratings = defaultdict(dict)
    movie_counts = defaultdict(int)
    sums = defaultdict(float)
    try:
        with RATINGS_SOURCE.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    uid, mid, rating = int(row["userId"]), int(row["movieId"]), float(row["rating"])
                except Exception:
                    continue
                if mid not in store["movies"]:
                    continue
                user_ratings[uid][mid] = rating
                movie_counts[mid] += 1
                sums[mid] += rating
    except Exception as exc:
        print(f"[MovieMatch] WARN: read ratings.csv failed: {exc}")
        return

    for mid, cnt in movie_counts.items():
        if mid in store["movies"] and cnt > 0:
            store["movies"][mid]["rating_count"] = cnt
            store["movies"][mid]["average_rating"] = round(sums[mid] / cnt, 4)

    valid_movies = {mid for mid, cnt in movie_counts.items() if cnt >= MIN_RATINGS_PER_MOVIE}
    user_means = {uid: sum(r.values()) / len(r.values())
                  for uid, r in user_ratings.items() if r}
    user_centered, centered_by_movie = {}, {mid: {} for mid in valid_movies}
    for uid, rmap in user_ratings.items():
        mean = user_means.get(uid, 0.0)
        uc = {}
        for mid, rating in rmap.items():
            if mid not in valid_movies:
                continue
            c = rating - mean
            uc[mid] = c
            centered_by_movie[mid][uid] = c
        if uc:
            user_centered[uid] = uc
    norms = {mid: math.sqrt(sum(v * v for v in umap.values())) if umap else 0.0
             for mid, umap in centered_by_movie.items()}
    store["rating_data"] = {"user_centered": user_centered,
                            "centered_by_movie": centered_by_movie,
                            "norms": norms, "valid_movies": valid_movies,
                            "movie_counts": dict(movie_counts)}


def _load_movies_from_source() -> dict:
    result = {}
    if not MOVIES_SOURCE.exists():
        return result
    try:
        with MOVIES_SOURCE.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mid = int(row["movieId"])
                except Exception:
                    continue
                result[mid] = {"movie_id": mid, "title": row.get("title") or "",
                               "genres": row.get("genres") or "",
                               "average_rating": 0.0, "rating_count": 0}
    except Exception as exc:
        print(f"[MovieMatch] WARN: read movies.csv failed: {exc}")
    return result


def _load_links_from_source() -> dict:
    result = {}
    if not LINKS_SOURCE.exists():
        return result
    try:
        with LINKS_SOURCE.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mid = int(row["movieId"])
                except Exception:
                    continue
                imdb = (row.get("imdbId") or "").strip() or None
                if imdb and imdb.lower() in ("nan", "none"):
                    imdb = None
                tmdb_raw = (row.get("tmdbId") or "").strip()
                tmdb = None
                if tmdb_raw and tmdb_raw.lower() not in ("nan", "none"):
                    try:
                        tmdb = int(float(tmdb_raw))
                    except Exception:
                        tmdb = None
                result[mid] = {"imdb_id": imdb, "tmdb_id": tmdb}
    except Exception as exc:
        print(f"[MovieMatch] WARN: read links.csv failed: {exc}")
    return result


def _load_tags_from_source() -> dict:
    result = {}
    if not TAGS_SOURCE.exists():
        return result
    try:
        tag_counts = {}
        with TAGS_SOURCE.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mid = int(row["movieId"])
                except Exception:
                    continue
                tag = (row.get("tag") or "").strip()
                if not tag:
                    continue
                tag_counts.setdefault(mid, {})
                tag_counts[mid][tag] = tag_counts[mid].get(tag, 0) + 1
        for mid, tc in tag_counts.items():
            top = sorted(tc.items(), key=lambda kv: kv[1], reverse=True)[:MAX_TAGS_PER_MOVIE]
            result[mid] = [t for t, _ in top]
    except Exception as exc:
        print(f"[MovieMatch] WARN: read tags.csv failed: {exc}")
    return result


def build_fallback_store() -> dict:
    movies_by_id, links_by_id, tags_by_id, similar_by_id = {}, {}, {}, {}
    try:
        if MOVIES_READY.exists():
            with MOVIES_READY.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        mid = int(row["movie_id"])
                    except Exception:
                        continue
                    movies_by_id[mid] = {
                        "movie_id": mid, "title": row.get("title") or "",
                        "genres": row.get("genres") or "",
                        "average_rating": float(row.get("average_rating") or 0),
                        "rating_count": int(float(row.get("rating_count") or 0)),
                    }
        if LINKS_READY.exists():
            with LINKS_READY.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        mid = int(row["movie_id"])
                    except Exception:
                        continue
                    imdb = row.get("imdb_id") or None
                    if isinstance(imdb, str) and imdb.strip().lower() in ("", "nan", "none"):
                        imdb = None
                    tmdb_raw = row.get("tmdb_id")
                    tmdb = None
                    if tmdb_raw not in (None, "", "nan", "None"):
                        try:
                            tmdb = int(float(tmdb_raw))
                        except Exception:
                            tmdb = None
                    links_by_id[mid] = {"imdb_id": imdb, "tmdb_id": tmdb}
        if TAGS_READY.exists():
            with TAGS_READY.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        mid = int(row["movie_id"])
                    except Exception:
                        continue
                    tag = (row.get("tag") or "").strip()
                    if tag:
                        tags_by_id.setdefault(mid, []).append(tag)
        if SIMILARITIES_READY.exists():
            with SIMILARITIES_READY.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        mid = int(row["movie_id"])
                        smid = int(row["similar_movie_id"])
                        sim = float(row["similarity"])
                        common = int(float(row["common_raters"]))
                        rank = int(float(row["rank"]))
                    except Exception:
                        continue
                    similar_by_id.setdefault(mid, []).append({
                        "movie_id": smid, "similar_movie_id": smid,
                        "similarity": sim, "common_raters": common, "rank": rank})
            for mid in similar_by_id:
                similar_by_id[mid].sort(key=lambda r: r["rank"])
    except Exception as exc:
        print(f"[MovieMatch] WARN: ready-CSV fallback load failed: {exc}")

    source_movies = _load_movies_from_source()
    if source_movies and len(source_movies) > len(movies_by_id):
        movies_by_id = source_movies
    source_links = _load_links_from_source()
    if source_links and len(source_links) > len(links_by_id):
        links_by_id = source_links
    source_tags = _load_tags_from_source()
    if source_tags and len(source_tags) > len(tags_by_id):
        tags_by_id = source_tags

    store = {"movies": movies_by_id, "links": links_by_id,
             "tags": tags_by_id, "similarities": similar_by_id, "rating_data": None}
    if RATINGS_SOURCE.exists() and movies_by_id:
        _load_ratings_data_into_store(store)

    _prepare_movie_metadata(movies_by_id)
    total_movies = len(movies_by_id)
    cat_counts = defaultdict(int)
    for m in movies_by_id.values():
        for slug in (m.get("_category_slugs") or set()):
            cat_counts[slug] += 1

    print(f"[MovieMatch] INFO: Fallback store: {total_movies:,} movies, "
          f"{len(links_by_id):,} links, {len(tags_by_id):,} tagged, "
          f"{len(similar_by_id):,} similar lists.")
    print("[MovieMatch] INFO: Phân loại 12 thể loại:")
    for c in GENRE_CATEGORIES:
        print(f"    {c['name']:<28s} {cat_counts.get(c['slug'], 0):>6,}")
    return store


# ============================================================================
# WEB APP
# ============================================================================

def create_app():
    from fastapi import FastAPI, Form, Query, Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
    from jinja2 import DictLoader, Environment
    from sqlalchemy import bindparam, create_engine, text
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import sessionmaker
    from starlette.middleware.base import BaseHTTPMiddleware

    def _count_csv_movies() -> int:
        if not MOVIES_SOURCE.exists():
            return 0
        try:
            with MOVIES_SOURCE.open("r", encoding="utf-8", newline="") as f:
                return sum(1 for _ in csv.DictReader(f))
        except Exception:
            return 0

    csv_movie_count = _count_csv_movies()
    RUNTIME["csv_movie_count"] = csv_movie_count

    engine_kwargs = {"pool_pre_ping": True, "pool_size": 2, "max_overflow": 1,
                     "pool_timeout": 10, "pool_recycle": 300}
    if DATABASE_URL.startswith("postgresql"):
        engine_kwargs["connect_args"] = {"connect_timeout": 5}
    engine = create_engine(DATABASE_URL, **engine_kwargs)
    SessionLocal = sessionmaker(bind=engine, autoflush=False,
                                autocommit=False, expire_on_commit=False)

    try:
        with engine.begin() as conn:
            for statement in SCHEMA_SQL.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(text(statement))
        with engine.connect() as conn:
            cnt = conn.execute(text("SELECT COUNT(*) FROM movies")).scalar()
            scnt = conn.execute(text("SELECT COUNT(*) FROM movie_similarities")).scalar()
            RUNTIME["db_connected"] = True
            db_movie_count = int(cnt or 0)
            use_db = db_movie_count >= MIN_DB_MOVIES
            if use_db and csv_movie_count > 0 and db_movie_count < csv_movie_count:
                use_db = False
            RUNTIME["db_ready"] = use_db
            RUNTIME["db_similarities_ready"] = bool(scnt and int(scnt) > 0)
    except Exception as exc:
        print(f"[MovieMatch] WARN: DB/schema init failed: {exc}")
        RUNTIME["db_connected"] = False
        RUNTIME["db_ready"] = False
        RUNTIME["db_similarities_ready"] = False

    def ensure_store() -> dict:
        if RUNTIME["store"] is None:
            RUNTIME["store"] = build_fallback_store()
        return RUNTIME["store"]

    if not RUNTIME["db_ready"]:
        ensure_store()

    def safe_next(next_url):
        if not next_url:
            return "/"
        n = next_url.strip()
        return n if n.startswith("/") and not n.startswith("//") else "/"

    def pagination_pages(page: int, total_pages: int) -> list:
        if total_pages <= 7:
            return list(range(1, total_pages + 1))
        pages = {1, total_pages, page - 1, page, page + 1}
        if page <= 3:
            pages.update([2, 3, 4])
        if page >= total_pages - 2:
            pages.update([total_pages - 3, total_pages - 2, total_pages - 1])
        clean = sorted(p for p in pages if 1 <= p <= total_pages)
        out, prev = [], 0
        for p in clean:
            if prev and p > prev + 1:
                out.append(None)
            out.append(p)
            prev = p
        return out

    def get_categories_cached(db) -> list:
        if RUNTIME["genres_cache"] is not None:
            return RUNTIME["genres_cache"]
        counts = {c["slug"]: 0 for c in GENRE_CATEGORIES}
        if RUNTIME["db_ready"]:
            try:
                rows = db.execute(text("SELECT genres FROM movies")).scalars().all()
                for g_str in rows:
                    g_list = [g for g in (g_str or "").split("|") if g]
                    for slug in get_movie_category_slugs(g_list):
                        counts[slug] = counts.get(slug, 0) + 1
                out = [dict(c, count=counts.get(c["slug"], 0), url=c["slug"])
                       for c in GENRE_CATEGORIES]
                RUNTIME["genres_cache"] = out
                return out
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB categories count failed: {exc}")
        store = ensure_store()
        for m in store["movies"].values():
            for slug in (m.get("_category_slugs") or set()):
                counts[slug] = counts.get(slug, 0) + 1
        out = [dict(c, count=counts.get(c["slug"], 0), url=c["slug"])
               for c in GENRE_CATEGORIES]
        RUNTIME["genres_cache"] = out
        return out

    SQL_YEAR_EXPR = r"COALESCE(CAST(substring(title from '\(([0-9]{4})\)') AS INTEGER), 0)"
    SORT_SQL = {
        "rating_desc": "average_rating DESC, rating_count DESC, movie_id ASC",
        "count_desc": "rating_count DESC, average_rating DESC, movie_id ASC",
        "year_desc": f"{SQL_YEAR_EXPR} DESC, rating_count DESC, movie_id ASC",
        "year_asc": f"{SQL_YEAR_EXPR} ASC, rating_count DESC, movie_id ASC",
        "title_asc": "LOWER(title) ASC, movie_id ASC",
        "title_desc": "LOWER(title) DESC, movie_id ASC",
    }

    def build_genre_match(tokens: list, params: dict, prefix: str) -> str:
        if not tokens:
            return "(1=0)"
        parts = []
        for i, tok in enumerate(tokens):
            k = f"{prefix}{i}"
            parts.append(f"(genres = :{k}e OR genres LIKE :{k}s OR genres LIKE :{k}b OR genres LIKE :{k}m)")
            params[f"{k}e"] = tok
            params[f"{k}s"] = f"{tok}|%"
            params[f"{k}b"] = f"%|{tok}"
            params[f"{k}m"] = f"%|{tok}|%"
        return "(" + " OR ".join(parts) + ")"

    def add_category_clause(cat: dict, params: dict, prefix: str) -> str:
        if cat["slug"] == "documentary-other":
            all_g = sorted(ALL_MATCHED_RAW_GENRES)
            inner = build_genre_match(all_g, params, prefix + "all")
            return f"(genres = '' OR genres IS NULL OR NOT {inner})"
        return build_genre_match(sorted(cat["match"]), params, prefix + "m")

    def fetch_tags_db(db, movie_ids: list) -> dict:
        if not movie_ids:
            return {}
        try:
            stmt = text("SELECT movie_id, tag FROM movie_tags "
                        "WHERE movie_id IN :ids ORDER BY movie_id ASC, tag_count DESC"
                        ).bindparams(bindparam("ids", expanding=True))
            res = {}
            for row in db.execute(stmt, {"ids": list(movie_ids)}).mappings().all():
                mid = int(row["movie_id"])
                if len(res.setdefault(mid, [])) < MAX_TAGS_PER_MOVIE:
                    res[mid].append(row["tag"])
            return res
        except Exception as exc:
            print(f"[MovieMatch] WARN: fetch tags failed: {exc}")
            return {}

    def db_enrich_movies(db, rows) -> list:
        if not rows:
            return []
        ids = [int(r["movie_id"]) for r in rows]
        tags_map = fetch_tags_db(db, ids)
        links_map = {}
        try:
            stmt = text("SELECT movie_id, imdb_id, tmdb_id FROM movie_links "
                        "WHERE movie_id IN :ids").bindparams(bindparam("ids", expanding=True))
            for r in db.execute(stmt, {"ids": ids}).mappings().all():
                links_map[int(r["movie_id"])] = {"imdb_id": r["imdb_id"], "tmdb_id": r["tmdb_id"]}
        except Exception as exc:
            print(f"[MovieMatch] WARN: fetch links failed: {exc}")
        out = []
        for r in rows:
            mid = int(r["movie_id"])
            link = links_map.get(mid, {})
            out.append(decorate_movie({
                "movie_id": mid, "title": r["title"] or "",
                "genres": r["genres"] or "",
                "average_rating": r["average_rating"] or 0,
                "rating_count": r["rating_count"] or 0,
                "imdb_id": link.get("imdb_id"),
                "tmdb_id": link.get("tmdb_id"),
                "tags": tags_map.get(mid, []),
            }))
        return out

    def fallback_list_movies(q, category_slug, sort, page, page_size):
        store = ensure_store()
        ql = (q or "").strip().lower()
        cat_slug = (category_slug or "").strip()
        if cat_slug and cat_slug not in CATEGORY_BY_SLUG:
            return [], 0
        filtered = []
        for m in store["movies"].values():
            if ql and ql not in (m.get("_title_lower") or ""):
                continue
            if cat_slug and cat_slug not in (m.get("_category_slugs") or set()):
                continue
            filtered.append(m)
        if sort == "rating_desc":
            filtered.sort(key=lambda m: (float(m.get("average_rating") or 0),
                                         int(m.get("rating_count") or 0)), reverse=True)
        elif sort == "year_desc":
            filtered.sort(key=lambda m: (int(m.get("_year") or 0),
                                         int(m.get("rating_count") or 0)), reverse=True)
        elif sort == "year_asc":
            filtered.sort(key=lambda m: (int(m.get("_year") or 9999),
                                         -int(m.get("rating_count") or 0)))
        elif sort == "title_asc":
            filtered.sort(key=lambda m: m.get("_title_lower") or "")
        elif sort == "title_desc":
            filtered.sort(key=lambda m: m.get("_title_lower") or "", reverse=True)
        else:
            filtered.sort(key=lambda m: (int(m.get("rating_count") or 0),
                                         float(m.get("average_rating") or 0)), reverse=True)
        total = len(filtered)
        start = (page - 1) * page_size
        return [enrich_fallback_movie(store, int(m["movie_id"]))
                for m in filtered[start:start + page_size]], total

    def list_movies_service(db, q="", category_slug="", sort="count_desc",
                            page=1, page_size=24):
        page = max(1, int(page))
        page_size = max(1, min(100, int(page_size)))
        if RUNTIME["db_ready"]:
            try:
                where, params = ["1=1"], {}
                if q and q.strip():
                    where.append("LOWER(title) LIKE LOWER(:pattern)")
                    params["pattern"] = f"%{q.strip()}%"
                if category_slug and category_slug.strip():
                    cat = CATEGORY_BY_SLUG.get(category_slug.strip())
                    if not cat:
                        return [], 0
                    where.append(add_category_clause(cat, params, "c"))
                where_sql = " AND ".join(where)
                order_sql = SORT_SQL.get(sort, SORT_SQL["count_desc"])
                total = int(db.execute(text(f"SELECT COUNT(*) FROM movies WHERE {where_sql}"),
                                       dict(params)).scalar() or 0)
                sel_params = dict(params)
                sel_params["limit"] = page_size
                sel_params["offset"] = (page - 1) * page_size
                rows = db.execute(text(
                    "SELECT movie_id, title, genres, average_rating, rating_count "
                    f"FROM movies WHERE {where_sql} ORDER BY {order_sql} "
                    "LIMIT :limit OFFSET :offset"), sel_params).mappings().all()
                return db_enrich_movies(db, rows), total
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB list failed: {exc}")
        return fallback_list_movies(q, category_slug, sort, page, page_size)

    def get_movie_service(db, movie_id: int):
        movie_id = int(movie_id)
        if RUNTIME["db_ready"]:
            try:
                row = db.execute(text(
                    "SELECT m.movie_id, m.title, m.genres, m.average_rating, "
                    "m.rating_count, l.imdb_id, l.tmdb_id "
                    "FROM movies m LEFT JOIN movie_links l "
                    "ON l.movie_id = m.movie_id WHERE m.movie_id = :id"
                ), {"id": movie_id}).mappings().first()
                if not row:
                    return None
                tags_map = fetch_tags_db(db, [movie_id])
                return decorate_movie({
                    "movie_id": int(row["movie_id"]), "title": row["title"] or "",
                    "genres": row["genres"] or "",
                    "average_rating": row["average_rating"] or 0,
                    "rating_count": row["rating_count"] or 0,
                    "imdb_id": row["imdb_id"], "tmdb_id": row["tmdb_id"],
                    "tags": tags_map.get(movie_id, []),
                })
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB get movie failed: {exc}")
        return enrich_fallback_movie(ensure_store(), movie_id)

    def fallback_get_similar(movie_id: int, limit: int = 20) -> list:
        store = ensure_store()
        sims = lazy_similar_for_movie(store, int(movie_id), limit)
        out = []
        for s in sims:
            target = enrich_fallback_movie(store, int(s["similar_movie_id"]))
            if not target:
                continue
            target["similarity"] = float(s.get("similarity") or 0)
            target["common_raters"] = int(s.get("common_raters") or 0)
            target["rank"] = int(s.get("rank") or 0)
            out.append(target)
        return out

    def get_similar_service(db, movie_id: int, limit: int = 20) -> list:
        movie_id = int(movie_id)
        if RUNTIME["db_ready"] and RUNTIME["db_similarities_ready"]:
            try:
                rows = db.execute(text(
                    "SELECT m.movie_id, m.title, m.genres, m.average_rating, "
                    "m.rating_count, s.similarity, s.common_raters, s.rank, "
                    "l.imdb_id, l.tmdb_id "
                    "FROM movie_similarities s "
                    "JOIN movies m ON m.movie_id = s.similar_movie_id "
                    "LEFT JOIN movie_links l ON l.movie_id = m.movie_id "
                    "WHERE s.movie_id = :id ORDER BY s.rank ASC LIMIT :limit"
                ), {"id": movie_id, "limit": limit}).mappings().all()
                if rows:
                    ids = [int(r["movie_id"]) for r in rows]
                    tags_map = fetch_tags_db(db, ids)
                    out = []
                    for r in rows:
                        mid = int(r["movie_id"])
                        out.append(decorate_movie({
                            "movie_id": mid, "title": r["title"] or "",
                            "genres": r["genres"] or "",
                            "average_rating": r["average_rating"] or 0,
                            "rating_count": r["rating_count"] or 0,
                            "imdb_id": r["imdb_id"], "tmdb_id": r["tmdb_id"],
                            "tags": tags_map.get(mid, []),
                            "similarity": r["similarity"],
                            "common_raters": r["common_raters"], "rank": r["rank"],
                        }))
                    return out
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB similar failed: {exc}")
        return fallback_get_similar(movie_id, limit)

    def get_movies_by_ids_service(db, ids: list) -> list:
        clean_ids = [int(i) for i in ids]
        if not clean_ids:
            return []
        if RUNTIME["db_ready"]:
            try:
                stmt = text("SELECT movie_id, title, genres, average_rating, rating_count "
                            "FROM movies WHERE movie_id IN :ids"
                            ).bindparams(bindparam("ids", expanding=True))
                rows = db.execute(stmt, {"ids": clean_ids}).mappings().all()
                items = db_enrich_movies(db, rows)
                by_id = {int(m["movie_id"]): m for m in items}
                return [by_id[i] for i in clean_ids if i in by_id]
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB get movies by ids failed: {exc}")
        store = ensure_store()
        return [e for mid in clean_ids if (e := enrich_fallback_movie(store, mid))]

    def get_current_user(request: Request, db):
        token = request.cookies.get("mm_session")
        if not token:
            return None
        parsed = parse_session_token(token)
        if not parsed:
            return None
        if RUNTIME["db_ready"]:
            try:
                row = db.execute(text(
                    "SELECT user_id, username, created_at FROM app_users "
                    "WHERE user_id = :uid AND LOWER(username) = LOWER(:u)"
                ), {"uid": parsed["user_id"], "u": parsed["username"]}).mappings().first()
                if row:
                    return {"user_id": int(row["user_id"]), "username": row["username"],
                            "created_at": str(row["created_at"])[:10], "source": "db"}
            except Exception:
                pass
        u = file_get_user_by_id(parsed["user_id"])
        if u and u["username"].strip().lower() == parsed["username"].strip().lower():
            return {"user_id": int(u["user_id"]), "username": u["username"],
                    "created_at": u.get("created_at", ""), "source": "file"}
        return None

    def authenticate_user(db, username: str, password: str):
        uname = username.strip()
        if RUNTIME["db_ready"]:
            try:
                row = db.execute(text(
                    "SELECT user_id, username, password_hash, created_at "
                    "FROM app_users WHERE LOWER(username) = LOWER(:u)"
                ), {"u": uname}).mappings().first()
                if row:
                    if verify_password(password, row["password_hash"]):
                        return {"user_id": int(row["user_id"]), "username": row["username"],
                                "created_at": str(row["created_at"])[:10], "source": "db"}
                    return None
            except Exception as exc:
                print(f"[MovieMatch] WARN: DB auth failed: {exc}")
        u = file_get_user_by_username(uname)
        if u and verify_password(password, u.get("password_hash", "")):
            return {"user_id": int(u["user_id"]), "username": u["username"],
                    "created_at": u.get("created_at", ""), "source": "file"}
        return None

    def create_user_account(db, username: str, password: str):
        uname = username.strip()
        pw_hash = hash_password(password)
        if RUNTIME["db_ready"]:
            try:
                exists = db.execute(text(
                    "SELECT 1 FROM app_users WHERE LOWER(username) = LOWER(:u)"
                ), {"u": uname}).first()
                if exists:
                    return None, "Tên đăng nhập đã tồn tại."
                row = db.execute(text(
                    "INSERT INTO app_users (username, password_hash) "
                    "VALUES (:u, :p) RETURNING user_id, username, created_at"
                ), {"u": uname, "p": pw_hash}).mappings().first()
                db.commit()
                return {"user_id": int(row["user_id"]), "username": row["username"],
                        "created_at": str(row["created_at"])[:10], "source": "db"}, None
            except IntegrityError:
                db.rollback()
                return None, "Tên đăng nhập đã tồn tại."
            except Exception as exc:
                db.rollback()
                print(f"[MovieMatch] WARN: DB create user failed, fallback: {exc}")
        u, err = file_create_user(uname, pw_hash)
        if err:
            return None, err
        return {"user_id": int(u["user_id"]), "username": u["username"],
                "created_at": u.get("created_at", ""), "source": "file"}, None

    def change_password_service(db, user: dict, current_pw: str, new_pw: str):
        if user.get("source") == "db":
            try:
                row = db.execute(text("SELECT password_hash FROM app_users WHERE user_id = :u"),
                                 {"u": user["user_id"]}).mappings().first()
                if not row or not verify_password(current_pw, row["password_hash"]):
                    return "Mật khẩu hiện tại không đúng."
                db.execute(text("UPDATE app_users SET password_hash = :p WHERE user_id = :u"),
                           {"p": hash_password(new_pw), "u": user["user_id"]})
                db.commit()
                return None
            except Exception:
                db.rollback()
                return "Không thể đổi mật khẩu lúc này."
        u = file_get_user_by_id(user["user_id"])
        if not u or not verify_password(current_pw, u.get("password_hash", "")):
            return "Mật khẩu hiện tại không đúng."
        file_change_password(user["user_id"], hash_password(new_pw))
        return None

    def delete_account_service(db, user: dict, password: str):
        if user.get("source") == "db":
            try:
                row = db.execute(text("SELECT password_hash FROM app_users WHERE user_id = :u"),
                                 {"u": user["user_id"]}).mappings().first()
                if not row or not verify_password(password, row["password_hash"]):
                    return "Mật khẩu xác nhận không đúng."
                db.execute(text("DELETE FROM app_users WHERE user_id = :u"),
                           {"u": user["user_id"]})
                db.commit()
                return None
            except Exception:
                db.rollback()
                return "Không thể xóa tài khoản lúc này."
        u = file_get_user_by_id(user["user_id"])
        if not u or not verify_password(password, u.get("password_hash", "")):
            return "Mật khẩu xác nhận không đúng."
        file_delete_user(user["user_id"])
        return None

    def get_favorite_ids_ordered(db, user: dict) -> list:
        if not user:
            return []
        if user.get("source") == "db":
            try:
                rows = db.execute(text(
                    "SELECT movie_id FROM user_favorites WHERE user_id = :u "
                    "ORDER BY created_at DESC, movie_id DESC"
                ), {"u": user["user_id"]}).scalars().all()
                return [int(x) for x in rows]
            except Exception:
                return []
        return list(reversed(file_get_favorites(user["username"])))

    def toggle_favorite_service(db, user: dict, movie_id: int):
        if user.get("source") == "db":
            try:
                mid, uid = int(movie_id), int(user["user_id"])
                exists = db.execute(text(
                    "SELECT 1 FROM user_favorites WHERE user_id = :u AND movie_id = :m"
                ), {"u": uid, "m": mid}).first()
                if exists:
                    db.execute(text("DELETE FROM user_favorites WHERE user_id = :u AND movie_id = :m"),
                               {"u": uid, "m": mid})
                    favorited = False
                else:
                    db.execute(text("INSERT INTO user_favorites (user_id, movie_id) "
                                    "VALUES (:u, :m) ON CONFLICT DO NOTHING"),
                               {"u": uid, "m": mid})
                    favorited = True
                db.commit()
                cnt = int(db.execute(text("SELECT COUNT(*) FROM user_favorites WHERE user_id = :u"),
                                     {"u": uid}).scalar() or 0)
                return favorited, cnt
            except Exception as exc:
                db.rollback()
                print(f"[MovieMatch] WARN: DB toggle favorite failed: {exc}")
                return False, 0
        return file_toggle_favorite(user["user_id"], user["username"], int(movie_id))

    # =====================================================================
    # TEMPLATES
    # =====================================================================

    BASE_HTML = r"""<!doctype html>
<html lang="vi" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{% block title %}KRYZON — Purple Cinema{% endblock %}</title>
  <script>
    (function () {
      try {
        var t = localStorage.getItem('kryzon-theme');
        if (t === 'dark') document.documentElement.setAttribute('data-theme', 'dark');
      } catch (e) {}
    })();
  </script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700;800&family=JetBrains+Mono:wght@600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --white:#fff; --bg:#F5F3FF; --primary:#7C3AED; --light:#A78BFA;
      --dark:#312E81; --muted:#5B568A; --border:rgba(49,46,129,0.13);
    }
    [data-theme="dark"] {
      --bg: #0f0d26;
      --white: #1a1836;
      --primary: #9F7AEA;
      --light: #B794F4;
      --dark: #E9D5FF;
      --muted: #A9A5D0;
      --border: rgba(167, 139, 250, 0.2);
    }
    * { box-sizing: border-box; }
    body { margin:0; font-family: Inter,system-ui,sans-serif; color:var(--dark);
           background:var(--bg); min-height:100vh; display:flex; flex-direction:column;
           transition: background-color .25s, color .25s; }
    a { color: inherit; }
    .site-header { position:sticky; top:0; z-index:60; background:var(--white);
                   border-bottom:1px solid var(--border); box-shadow:0 4px 20px rgba(49,46,129,.06);
                   transition: background-color .25s, border-color .25s; }
    .header-inner { max-width:1320px; margin:0 auto; padding:16px 28px; display:flex;
                    align-items:center; justify-content:space-between; gap:22px; }
    .brand { font-family:Poppins,Inter,sans-serif; font-size:26px; font-weight:800;
             letter-spacing:-0.8px; text-decoration:none; color:var(--dark);
             display:inline-flex; align-items:center; gap:3px; flex-shrink:0; }
    .brand-dot { color:var(--primary); }
    .main-nav { display:flex; align-items:center; gap:24px; }
    .nav-link { color:var(--dark); text-decoration:none; font-size:13.5px; font-weight:600;
                white-space:nowrap; opacity:.85; }
    .nav-link:hover, .nav-link.active { color:var(--primary); opacity:1; }
    .nav-dropdown { position:relative; }
    .dropdown-menu { display:none; position:absolute; top:100%; left:0;
                     min-width:280px; padding:10px; margin-top:10px; background:var(--white);
                     border:1px solid var(--border); border-radius:12px;
                     box-shadow:0 18px 50px rgba(49,46,129,.16); z-index:100; }
    .nav-dropdown:hover .dropdown-menu { display:block; }
    .dropdown-menu a { display:flex; justify-content:space-between; gap:14px;
                       padding:8px 10px; border-radius:8px; color:var(--dark);
                       text-decoration:none; font-size:12.5px; font-weight:500; }
    .dropdown-menu a:hover { background:var(--bg); color:var(--primary); }
    .dropdown-menu small { color:var(--primary); font-weight:700; }
    .header-actions { display:flex; align-items:center; gap:10px; }
    .header-search { display:flex; }
    .header-search input { width:160px; padding:9px 11px; font-size:12px; color:var(--dark);
                           background:var(--bg); border:1px solid var(--border); border-right:0;
                           border-radius:8px 0 0 8px; outline:none; font-family:inherit; }
    .header-search button { padding:9px 11px; border:1px solid var(--border);
                            border-radius:0 8px 8px 0; background:var(--bg); color:var(--primary);
                            cursor:pointer; font-weight:700; }
    .header-search button:hover { background:var(--primary); color:var(--white); }
    .btn-getstarted { display:inline-flex; align-items:center; justify-content:center;
                      padding:10px 20px; border-radius:8px; background:var(--primary);
                      color:#fff; text-decoration:none; font-size:11.5px; font-weight:800;
                      letter-spacing:.6px; white-space:nowrap; }
    .btn-getstarted:hover { background:#5B21B6; }
    .user-chip { display:inline-flex; align-items:center; gap:8px; padding:8px 13px;
                 border-radius:999px; background:var(--bg); color:var(--dark);
                 text-decoration:none; font-size:12.5px; font-weight:600;
                 border:1px solid var(--border); white-space:nowrap; }
    .user-chip:hover { border-color:var(--primary); color:var(--primary); }
    .fav-badge { display:inline-grid; place-items:center; min-width:20px; height:20px;
                 padding:0 5px; border-radius:999px; background:var(--primary);
                 color:#fff; font-size:11px; font-weight:800; }
    .logout-btn { background:none; border:1px solid var(--light); color:var(--dark);
                  border-radius:8px; padding:8px 12px; font-size:11.5px; font-weight:600;
                  cursor:pointer; font-family:inherit; }
    .logout-btn:hover { background:var(--primary); color:#fff; border-color:var(--primary); }

    /* === THEME TOGGLE === */
    .theme-toggle {
      display: inline-flex; align-items: center; justify-content: center;
      width: 38px; height: 38px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--bg);
      color: var(--dark); cursor: pointer; font-size: 18px; line-height: 1;
      transition: all .18s; padding: 0;
    }
    .theme-toggle:hover {
      border-color: var(--primary); background: var(--white);
      transform: scale(1.05) rotate(10deg);
    }
    .theme-toggle:active { transform: scale(0.95); }

    .page-wrap { width:min(1320px, calc(100% - 40px)); margin:0 auto; padding:26px 0 44px; flex:1; }
    .page-head { display:flex; align-items:flex-end; justify-content:space-between;
                 gap:18px; margin:8px 0 20px; }
    .page-title { font-family:Poppins,Inter,sans-serif; font-size:clamp(26px,3vw,34px);
                  margin:0; color:var(--dark); letter-spacing:-0.5px; }
    .page-title span { color:var(--primary); }
    .page-sub { color:var(--muted); font-size:13px; margin-top:6px; }

    .hero-frame { position:relative; border-radius:20px; overflow:hidden;
                  box-shadow:0 24px 60px rgba(49,46,129,.24);
                  border:1px solid rgba(167,139,250,.35); }
    .hero-slides { position:relative; min-height:560px; }
    .hero-slide { position:absolute; inset:0; opacity:0; visibility:hidden;
                  transition:opacity .65s ease; display:grid;
                  grid-template-columns:1.15fr .85fr; align-items:center; padding:48px 58px;
                  background-color:#312E81;
                  background-image:
                    radial-gradient(circle at 15% 20%, rgba(167,139,250,.35), transparent 45%),
                    radial-gradient(circle at 85% 80%, rgba(124,58,237,.5), transparent 45%),
                    linear-gradient(135deg, #1a1846 0%, #312E81 45%, #7C3AED 100%); }
    .hero-slide.active { opacity:1; visibility:visible; z-index:2; }
    .hero-content { position:relative; z-index:3; max-width:580px; }
    .hero-badge { display:inline-block; padding:5px 12px; border-radius:999px;
                  background:rgba(167,139,250,.25); color:#E9E3FF; font-size:11px; font-weight:700;
                  letter-spacing:.8px; margin-bottom:14px; border:1px solid rgba(167,139,250,.45); }
    .hero-title { font-family:Poppins,Inter,sans-serif; font-size:clamp(36px,4.8vw,60px);
                  line-height:1.04; font-weight:800; letter-spacing:-1.2px; margin:0 0 18px; color:#fff; }
    .hero-title span { color:#C4B5FD; }
    .hero-desc { color:#E3DEFF; font-size:14px; line-height:1.68; margin:0 0 22px; max-width:520px; }
    .hero-stats { display:flex; flex-wrap:wrap; gap:18px; margin-bottom:26px;
                  font-size:12.5px; color:#F5F3FF; font-weight:500; }
    .hero-buttons { display:flex; gap:12px; flex-wrap:wrap; }
    .btn-primary { display:inline-flex; align-items:center; justify-content:center; gap:8px;
                   background:var(--primary); color:#fff; text-decoration:none;
                   padding:12px 24px; border-radius:8px; border:0; font-family:inherit;
                   font-size:11.5px; font-weight:800; letter-spacing:.6px; cursor:pointer;
                   box-shadow:0 8px 22px rgba(124,58,237,.38); }
    .btn-primary:hover { background:#5B21B6; }
    .btn-outline { display:inline-flex; align-items:center; justify-content:center;
                   border:1.5px solid #fff; color:#fff; background:transparent;
                   text-decoration:none; padding:11px 22px; border-radius:8px;
                   font-size:11.5px; font-weight:800; letter-spacing:.5px; cursor:pointer; }
    .btn-outline:hover { background:#fff; color:#312E81; }
    .btn-primary.small, .btn-outline.small { padding:9px 15px; font-size:11px; }

    /* HERO IDENTITY CARD */
    .hero-art { position:relative; z-index:2; height:100%; display:flex;
                align-items:center; justify-content:center; }
    .hero-identity { position:relative; width:100%; max-width:380px;
                     padding:26px 24px; border-radius:18px;
                     background:linear-gradient(160deg, rgba(124,58,237,.9), rgba(49,46,129,.95));
                     border:1.5px solid rgba(167,139,250,.55);
                     box-shadow:0 28px 60px rgba(0,0,0,.48), 0 0 0 4px rgba(167,139,250,.15);
                     color:#fff; }
    .hi-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; }
    .hi-id { font-family:'JetBrains Mono', monospace; font-size:12px; font-weight:700;
             color:#DDD6FE; background:rgba(0,0,0,.35); padding:4px 10px; border-radius:6px; }
    .hi-genre-pill { font-size:9.5px; font-weight:700; text-transform:uppercase;
                     letter-spacing:.6px; color:#312E81; background:#C4B5FD;
                     padding:4px 10px; border-radius:999px; }
    .hi-initials { font-family:Poppins,Inter,sans-serif; font-size:72px; font-weight:800;
                   letter-spacing:-3px; line-height:1; opacity:.35; text-align:center;
                   margin:6px 0 10px; }
    .hi-title { font-family:Poppins,Inter,sans-serif; font-size:20px; font-weight:800;
                line-height:1.15; text-align:center; margin-bottom:18px;
                text-shadow:0 2px 10px rgba(0,0,0,.4); }
    .hi-row { display:flex; justify-content:space-between; gap:12px;
              padding:8px 0; border-bottom:1px dashed rgba(255,255,255,.18);
              font-size:11.5px; }
    .hi-row:last-child { border-bottom:0; }
    .hi-label { color:#C4B5FD; font-weight:600; text-transform:uppercase;
                letter-spacing:.5px; font-size:9.5px; flex-shrink:0; }
    .hi-value { color:#fff; font-weight:700; text-align:right; }
    .hi-kws { display:flex; flex-wrap:wrap; gap:4px; justify-content:flex-end; }
    .hi-kw { font-family:'JetBrains Mono', monospace; font-size:9.5px;
             background:rgba(0,0,0,.3); padding:2px 7px; border-radius:4px; color:#E9D5FF; }

    .hero-dots { position:absolute; bottom:20px; left:50%; transform:translateX(-50%);
                 display:flex; gap:9px; z-index:8; }
    .hero-dot { width:8px; height:8px; border-radius:999px; border:0; padding:0;
                background:rgba(255,255,255,.4); cursor:pointer; }
    .hero-dot.active { width:22px; background:#A78BFA; }

    .section { margin-top:44px; }
    .section-head { display:flex; justify-content:space-between; align-items:flex-end;
                    gap:16px; margin-bottom:18px; }
    .section-title { font-family:Poppins,Inter,sans-serif; font-size:22px; font-weight:700;
                     margin:0; color:var(--dark); }
    .section-title span { color:var(--primary); }
    .see-all { color:var(--primary); text-decoration:none; font-size:12.5px; font-weight:700; }

    .movie-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(168px, 1fr));
                  gap:22px 16px; }
    .movie-card { min-width:0; }
    .identity-wrap { position:relative; aspect-ratio:2/3; border-radius:12px; overflow:hidden;
                     background:#312E81; border:1px solid rgba(124,58,237,.25);
                     box-shadow:0 8px 24px rgba(49,46,129,.14);
                     transition:transform .2s, border-color .2s, box-shadow .2s; }
    .movie-card:hover .identity-wrap { transform:translateY(-5px); border-color:var(--primary);
                                        box-shadow:0 16px 36px rgba(49,46,129,.24); }
    .identity-visual { position:absolute; inset:0; display:flex; flex-direction:column;
                       padding:11px;
                       background:
                         radial-gradient(circle at 25% 15%, rgba(255,255,255,.22), transparent 48%),
                         radial-gradient(circle at 80% 85%, rgba(167,139,250,.35), transparent 52%),
                         linear-gradient(160deg, var(--p-bg1,#7C3AED) 0%, var(--p-bg2,#312E81) 82%);
                       color:#fff; }
    .id-top { display:flex; justify-content:space-between; align-items:flex-start;
              gap:6px; margin-bottom:4px; }
    .id-code { font-family:'JetBrains Mono',monospace; font-size:9px; font-weight:700;
               color:#E9D5FF; background:rgba(0,0,0,.38); padding:3px 6px; border-radius:4px;
               letter-spacing:.2px; white-space:nowrap; }
    .id-genre { font-size:8px; font-weight:700; text-transform:uppercase;
                letter-spacing:.4px; color:#fff; background:rgba(49,46,129,.75);
                padding:3px 6px; border-radius:999px; border:1px solid rgba(167,139,250,.45);
                text-align:right; line-height:1.15; max-width:58%;
                overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .id-initials { flex:1; display:flex; align-items:center; justify-content:center;
                   font-family:Poppins,Inter,sans-serif; font-size:52px; font-weight:800;
                   letter-spacing:-2.5px; opacity:.32; line-height:1; margin:4px 0; }
    .id-title { font-family:Poppins,Inter,sans-serif; font-size:12px; font-weight:800;
                line-height:1.18; color:#fff; text-shadow:0 2px 6px rgba(0,0,0,.5);
                display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;
                overflow:hidden; margin-bottom:6px; }
    .id-meta { display:flex; justify-content:space-between; align-items:center; gap:5px;
               font-size:9px; color:#DDD6FE; margin-bottom:5px; }
    .id-rating { font-weight:800; color:#fff; }
    .id-behavior { font-weight:500; opacity:.85; white-space:nowrap; }
    .id-keywords { display:flex; flex-wrap:wrap; gap:3px; min-height:11px; }
    .id-kw { font-family:'JetBrains Mono',monospace; font-size:7.5px;
             background:rgba(0,0,0,.3); color:#E9D5FF; padding:2px 4px;
             border-radius:3px; max-width:100%; overflow:hidden;
             text-overflow:ellipsis; white-space:nowrap; }
    .fav-btn { position:absolute; top:8px; right:8px; z-index:5; width:30px; height:30px;
               border-radius:50%; border:1px solid rgba(255,255,255,.35);
               background:rgba(49,46,129,0.82); color:#fff; display:grid;
               place-items:center; cursor:pointer; font-size:14px; line-height:1; padding:0; }
    .fav-btn:hover { background:var(--primary); transform:scale(1.06); }
    .fav-btn.active { background:var(--primary); border-color:#fff;
                      box-shadow:0 0 14px rgba(124,58,237,.7); }
    .poster-overlay { position:absolute; inset:0; z-index:3; display:flex;
                      align-items:center; justify-content:center;
                      background:linear-gradient(0deg, rgba(49,46,129,.85), rgba(124,58,237,.3));
                      color:#fff; text-decoration:none; font-size:11px;
                      font-weight:700; letter-spacing:.5px; opacity:0; transition:opacity .2s; }
    .identity-wrap:hover .poster-overlay { opacity:1; }
    .movie-card-body { padding:10px 2px 0; }
    .movie-title { display:block; color:var(--dark); font-weight:700; font-size:13px;
                   line-height:1.3; text-decoration:none; white-space:nowrap;
                   overflow:hidden; text-overflow:ellipsis; }
    .movie-title:hover { color:var(--primary); }
    .movie-meta { color:var(--muted); font-size:11px; margin-top:4px;
                  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .btn-remove { margin-top:7px; width:100%; padding:6px; font-size:11px; font-weight:600;
                  color:var(--dark); background:var(--bg); border:1px solid var(--light);
                  border-radius:6px; cursor:pointer; font-family:inherit; }
    .btn-remove:hover { background:var(--primary); color:#fff; }

    .genre-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr));
                  gap:16px; }
    .genre-card { position:relative; padding:22px; border-radius:14px; text-decoration:none;
                  color:#fff; overflow:hidden;
                  background:linear-gradient(135deg, #7C3AED, #312E81);
                  border:1px solid rgba(167,139,250,.3); }
    .genre-card:nth-child(3n+2) { background:linear-gradient(135deg, #312E81, #7C3AED); }
    .genre-card:nth-child(3n+3) { background:linear-gradient(135deg, #A78BFA, #7C3AED); color:#1a1836; }
    .genre-card:hover { transform:translateY(-4px); }
    .genre-card h3 { font-family:Poppins,Inter,sans-serif; font-size:18px; margin:0 0 5px; }
    .genre-card .raw { font-size:10.5px; text-transform:uppercase; letter-spacing:.6px; opacity:.8; }
    .genre-card .count { margin-top:14px; font-size:12px; font-weight:800; }

    .filter-bar { display:flex; flex-wrap:wrap; gap:10px; align-items:center;
                  margin:16px 0 18px; padding:14px 16px; background:var(--white);
                  border:1px solid var(--border); border-radius:14px; }
    .filter-bar input, .filter-bar select { background:var(--bg); color:var(--dark);
                                            border:1px solid var(--border); border-radius:8px;
                                            padding:10px 12px; font-size:13px; outline:none;
                                            font-family:inherit; }
    .filter-bar input { flex:1; min-width:190px; }
    .data-table-wrap { overflow-x:auto; border-radius:14px; border:1px solid var(--border);
                       background:var(--white); }
    .data-table { width:100%; border-collapse:collapse; min-width:1080px; font-size:12.5px; }
    .data-table th { text-align:left; padding:12px 14px; color:#fff;
                     background:#312E81; font-size:10.5px; letter-spacing:.6px;
                     text-transform:uppercase; }
    [data-theme="dark"] .data-table th { background:#2a2752; color:#E9D5FF; }
    .data-table td { padding:11px 14px; border-bottom:1px solid var(--border); }
    .data-table tr:hover td { background:var(--bg); }
    .table-title-cell { display:flex; align-items:center; gap:10px; min-width:260px; }

    .mini-identity { width:52px; height:72px; border-radius:8px; overflow:hidden;
                     flex-shrink:0; background:
                       radial-gradient(circle at 30% 20%, rgba(255,255,255,.25), transparent 55%),
                       linear-gradient(160deg, var(--p-bg1,#7C3AED), var(--p-bg2,#312E81));
                     display:flex; flex-direction:column; align-items:center;
                     justify-content:center; gap:2px; color:#fff;
                     font-family:Poppins,Inter,sans-serif;
                     border:1px solid rgba(124,58,237,.35); position:relative; }
    .mi-code { position:absolute; top:3px; left:0; right:0; text-align:center;
               font-family:'JetBrains Mono',monospace; font-size:7px; font-weight:700;
               color:#DDD6FE; letter-spacing:0; }
    .mi-initials { font-size:20px; font-weight:800; letter-spacing:-1.2px;
                   line-height:1; text-shadow:0 2px 6px rgba(0,0,0,.5); }
    .mi-genre { font-size:6.5px; text-transform:uppercase; letter-spacing:.3px;
                opacity:.8; text-align:center; padding:0 3px;
                overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
                max-width:100%; }

    .table-title-cell a { color:var(--dark); font-weight:700; text-decoration:none; }
    .table-title-cell a:hover { color:var(--primary); }
    .table-sub { color:var(--muted); font-size:11px; margin-top:3px; }
    .tag-chip, .genre-chip { display:inline-block; padding:2px 7px; border-radius:999px;
                             font-size:10px; margin:1px 3px 1px 0; text-decoration:none;
                             white-space:nowrap; font-weight:600; }
    .genre-chip { background:#EDE9FE; color:#312E81; border:1px solid #A78BFA; }
    [data-theme="dark"] .genre-chip { background:rgba(167,139,250,.2); color:#E9D5FF; }
    .genre-chip:hover { background:var(--primary); color:#fff; }
    .tag-chip { background:var(--bg); color:var(--primary); border:1px solid rgba(167,139,250,.45); }
    .link-chip { color:var(--primary); text-decoration:none; font-size:11px;
                 margin-right:8px; font-weight:700; }
    .action-btns { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
    .btn-outline-small { display:inline-flex; align-items:center; justify-content:center;
                         padding:6px 10px; border-radius:6px; font-size:11px;
                         text-decoration:none; border:1px solid var(--light);
                         color:var(--dark); background:var(--white); font-weight:600; }
    .btn-outline-small:hover { background:var(--primary); color:#fff; }
    .table-fav { position:static; width:28px; height:28px; }

    .pagination { display:flex; gap:6px; justify-content:center; flex-wrap:wrap; margin-top:26px; }
    .page-link { padding:8px 12px; border-radius:8px; text-decoration:none;
                 background:var(--white); color:var(--dark); font-size:12px;
                 border:1px solid var(--border); font-weight:600; }
    .page-link.active { background:var(--primary); border-color:var(--primary); color:#fff; }
    .page-link.disabled { opacity:.35; pointer-events:none; }
    .page-ellipsis { color:var(--muted); padding:8px 4px; font-size:12px; }

    .back-link { display:inline-flex; align-items:center; gap:8px; color:var(--primary);
                 text-decoration:none; font-size:13px; font-weight:600; margin:6px 0 16px; }
    .detail-header { display:grid; grid-template-columns:300px 1fr; gap:32px;
                     padding:28px; border-radius:20px; border:1px solid var(--border);
                     background:var(--white); }
    .detail-identity { position:relative; border-radius:16px; overflow:hidden;
                       background:
                         radial-gradient(circle at 25% 15%, rgba(255,255,255,.22), transparent 50%),
                         linear-gradient(160deg, var(--p-bg1,#7C3AED), var(--p-bg2,#312E81));
                       color:#fff; padding:22px; border:2px solid var(--light);
                       box-shadow:0 18px 42px rgba(49,46,129,.22); }
    .di-top { display:flex; justify-content:space-between; align-items:center;
              margin-bottom:8px; }
    .di-id { font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:700;
             color:#DDD6FE; background:rgba(0,0,0,.38); padding:4px 9px; border-radius:5px; }
    .di-genre { font-size:9px; font-weight:700; text-transform:uppercase;
                letter-spacing:.5px; color:#312E81; background:#C4B5FD;
                padding:4px 9px; border-radius:999px; }
    .di-initials { font-family:Poppins,Inter,sans-serif; font-size:88px; font-weight:800;
                   letter-spacing:-4px; line-height:1; opacity:.3; text-align:center;
                   margin:8px 0 12px; }
    .di-title { font-family:Poppins,Inter,sans-serif; font-size:16px; font-weight:800;
                line-height:1.2; text-align:center; margin-bottom:16px;
                text-shadow:0 2px 8px rgba(0,0,0,.4); }
    .di-stats { border-top:1px solid rgba(255,255,255,.2); padding-top:12px; }
    .di-stat { display:flex; justify-content:space-between; gap:10px; padding:7px 0;
               font-size:11.5px; border-bottom:1px dashed rgba(255,255,255,.14); }
    .di-stat:last-child { border-bottom:0; }
    .di-stat-label { color:#C4B5FD; font-weight:600; text-transform:uppercase;
                     letter-spacing:.4px; font-size:9px; flex-shrink:0; }
    .di-stat-value { color:#fff; font-weight:700; text-align:right; }
    .di-kw { font-family:'JetBrains Mono',monospace; font-size:9px;
             background:rgba(0,0,0,.32); padding:2px 6px; border-radius:4px;
             color:#E9D5FF; display:inline-block; margin:1px 2px; }

    .detail-info h1 { font-family:Poppins,Inter,sans-serif; font-size:clamp(26px,3.8vw,40px);
                      line-height:1.1; margin:0 0 12px; color:var(--dark); }
    .detail-meta-row { display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center;
                       color:var(--muted); font-size:13px; margin-bottom:14px; }
    .detail-rating { color:var(--primary); font-weight:800; }
    .detail-synopsis { color:#3f3b6b; font-size:14px; line-height:1.7; max-width:800px; }
    [data-theme="dark"] .detail-synopsis { color:#C4B5FD; }
    .detail-tags { margin:14px 0; }
    .detail-actions { display:flex; gap:10px; flex-wrap:wrap; margin-top:20px; }
    .detail-fav-btn { position:static; width:auto; height:auto; border-radius:8px;
                      padding:10px 16px; font-size:12px; display:inline-flex; gap:8px;
                      background:var(--primary); border-color:var(--primary); }
    .detail-fav-btn:not(.active) { background:var(--bg); color:var(--dark); border-color:var(--light); }

    .auth-wrap { max-width:460px; margin:34px auto; }
    .auth-card { background:var(--white); border:1px solid var(--border);
                 border-radius:20px; padding:34px; box-shadow:0 22px 60px rgba(49,46,129,.12); }
    .auth-card h1 { font-family:Poppins,Inter,sans-serif; font-size:26px; margin:0 0 6px;
                    color:var(--dark); }
    .auth-card .sub { color:var(--muted); font-size:13px; margin-bottom:22px; }
    .form-group { margin-bottom:16px; }
    .form-group label { display:block; font-size:12px; font-weight:700; margin-bottom:6px;
                        color:var(--dark); }
    .form-group input { width:100%; background:var(--bg); border:1px solid var(--border);
                        border-radius:10px; padding:12px 14px; color:var(--dark);
                        font-size:14px; outline:none; font-family:inherit; }
    .form-group input:focus { border-color:var(--primary); background:var(--white); }
    .btn-primary.wide, .btn-outline.wide { width:100%; justify-content:center; margin-top:6px; }
    .btn-outline.wide { border-color:var(--primary); color:var(--primary); cursor:pointer; font-family:inherit; }
    .form-error { background:#FEF2F2; border:1px solid #FCA5A5; color:#B91C1C;
                  padding:10px 12px; border-radius:10px; font-size:12px; margin-bottom:14px; }
    .form-success { background:#ECFDF5; border:1px solid #6EE7B7; color:#047857;
                    padding:10px 12px; border-radius:10px; font-size:12px; margin-bottom:14px; }
    .auth-alt { margin-top:16px; font-size:12.5px; color:var(--muted); text-align:center; }
    .auth-alt a { color:var(--primary); text-decoration:none; font-weight:700; }
    .account-grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
    .panel { background:var(--white); border:1px solid var(--border); border-radius:16px;
             padding:24px; }
    .panel h3 { font-family:Poppins,Inter,sans-serif; margin:0 0 14px; font-size:17px;
                color:var(--dark); }
    .info-row { display:flex; justify-content:space-between; gap:12px; padding:9px 0;
                border-bottom:1px dashed var(--border); font-size:13px; }
    .empty-box { text-align:center; padding:50px 24px; border-radius:16px;
                 background:var(--white); border:1.5px dashed var(--light); color:var(--muted); }
    .empty-box h2 { font-family:Poppins,Inter,sans-serif; color:var(--dark); margin:0 0 8px; }
    .site-footer { background:#312E81; color:#DDD6FE; padding:26px 20px;
                   text-align:center; font-size:12px; margin-top:auto; }
    [data-theme="dark"] .site-footer { background:#0a0817; color:#C4B5FD; }
    .site-footer strong { color:#fff; }
    [data-theme="dark"] .site-footer strong { color:#E9D5FF; }

    /* Dark overrides for specific text colors that use --dark variable as text */
    /* (all text using var(--dark) now becomes light automatically because variable flipped) */

    @media (max-width:980px) {
      .header-inner { flex-wrap:wrap; }
      .main-nav { order:3; width:100%; overflow-x:auto; gap:18px; }
      .header-search { display:none; }
      .hero-slide { grid-template-columns:1fr; padding:34px 28px; }
      .hero-art { display:none; }
      .detail-header { grid-template-columns:1fr; }
      .account-grid { grid-template-columns:1fr; }
    }
    @media (max-width:620px) {
      .page-wrap { width:calc(100% - 24px); }
      .movie-grid { grid-template-columns:repeat(auto-fill, minmax(135px, 1fr)); }
    }
  </style>
</head>
<body>
  <header class="site-header">
    <div class="header-inner">
      <a class="brand" href="/">KRYZON<span class="brand-dot">.</span></a>
      <nav class="main-nav">
        <a class="nav-link {% if request.url.path == '/' %}active{% endif %}" href="/">Trang chủ</a>
        <a class="nav-link {% if request.url.path.startswith('/movies') or request.url.path.startswith('/movie/') %}active{% endif %}" href="/movies">Danh sách phim</a>
        <div class="nav-dropdown">
          <a class="nav-link {% if request.url.path.startswith('/genres') %}active{% endif %}" href="/genres">Thể loại ▾</a>
          <div class="dropdown-menu">
            {% for g in nav_genres %}
            <a href="/genres/{{ g.url }}">{{ g.vn }} <small>{{ g.count }}</small></a>
            {% endfor %}
          </div>
        </div>
        <a class="nav-link {% if request.url.path.startswith('/favorites') %}active{% endif %}" href="/favorites">Yêu thích</a>
        <a class="nav-link {% if request.url.path.startswith('/search') %}active{% endif %}" href="/search">Tìm kiếm</a>
      </nav>
      <div class="header-actions">
        <form class="header-search" action="/search" method="get">
          <input name="q" value="{{ header_q }}" placeholder="Tìm phim...">
          <button type="submit" aria-label="Tìm kiếm">⌕</button>
        </form>
        <button type="button" class="theme-toggle" data-theme-toggle title="Đổi giao diện Sáng/Tối" aria-label="Chuyển giao diện">
          <span data-theme-icon>🌙</span>
        </button>
        {% if current_user %}
        <a class="user-chip" href="/account">👤 {{ current_user.username }} <span class="fav-badge" id="fav-count-badge">{{ fav_count }}</span></a>
        <form method="post" action="/logout" style="display:inline">
          <button class="logout-btn" type="submit">Đăng xuất</button>
        </form>
        {% else %}
        <a class="btn-getstarted" href="/login">ĐĂNG NHẬP</a>
        {% endif %}
      </div>
    </div>
  </header>
  <main class="page-wrap">
    {% block content %}{% endblock %}
  </main>
  <footer class="site-footer">
    <strong>KRYZON · MovieMatch</strong> — Purple Cinema · 12 thể loại · Identity Card · Sáng/Tối
  </footer>
  <script>
    (function () {
      // === HERO SLIDER ===
      var slides = Array.prototype.slice.call(document.querySelectorAll('.hero-slide'));
      var dots = Array.prototype.slice.call(document.querySelectorAll('.hero-dot'));
      var idx = 0, timer = null;
      function show(n) {
        if (!slides.length) return;
        idx = (n + slides.length) % slides.length;
        slides.forEach(function (s, i) { s.classList.toggle('active', i === idx); });
        dots.forEach(function (d, i) { d.classList.toggle('active', i === idx); });
      }
      function start() {
        if (timer) clearInterval(timer);
        if (slides.length > 1) timer = setInterval(function () { show(idx + 1); }, 7000);
      }
      dots.forEach(function (d, i) { d.addEventListener('click', function () { show(i); start(); }); });
      show(0); start();

      // === FAVORITE TOGGLE ===
      document.addEventListener('click', async function (e) {
        var btn = e.target.closest('[data-fav-btn]');
        if (!btn) return;
        e.preventDefault();
        var mid = btn.getAttribute('data-fav-btn');
        try {
          var res = await fetch('/api/favorites/toggle/' + mid, { method: 'POST', credentials: 'same-origin' });
          if (res.status === 401) {
            window.location.href = '/login?next=' + encodeURIComponent(window.location.pathname);
            return;
          }
          var data = await res.json();
          if (!res.ok) return;
          document.querySelectorAll('[data-fav-btn="' + mid + '"]').forEach(function (b) {
            b.classList.toggle('active', !!data.favorited);
          });
          var badge = document.getElementById('fav-count-badge');
          if (badge) badge.textContent = data.count;
        } catch (err) {}
      });

      // === THEME TOGGLE ===
      var currentTheme = document.documentElement.getAttribute('data-theme') || 'light';
      function updateThemeIcons() {
        document.querySelectorAll('[data-theme-icon]').forEach(function (el) {
          el.textContent = currentTheme === 'dark' ? '☀️' : '🌙';
        });
      }
      document.addEventListener('click', function (e) {
        var btn = e.target.closest('[data-theme-toggle]');
        if (!btn) return;
        e.preventDefault();
        currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
        if (currentTheme === 'dark') {
          document.documentElement.setAttribute('data-theme', 'dark');
        } else {
          document.documentElement.setAttribute('data-theme', 'light');
        }
        try { localStorage.setItem('kryzon-theme', currentTheme); } catch (err) {}
        updateThemeIcons();
      });
      updateThemeIcons();
    })();
  </script>
</body>
</html>
"""

    MACROS_HTML = r"""{% macro movie_card(movie, fav_ids, show_remove=false) %}
<article class="movie-card">
  <div class="identity-wrap">
    <div class="identity-visual" style="--p-bg1: {{ movie.poster_bg1 }}; --p-bg2: {{ movie.poster_bg2 }};">
      <div class="id-top">
        <span class="id-code">#{{ movie.movie_id }}</span>
        <span class="id-genre">{{ movie.primary_genre_vn }}</span>
      </div>
      <div class="id-initials">{{ movie.poster_initials }}</div>
      <div class="id-title">{{ movie.clean_title }}</div>
      <div class="id-meta">
        <span class="id-rating">⭐ {{ "%.1f"|format(movie.rating10 or 0) }}</span>
        <span class="id-behavior">{{ movie.identity_behavior_short }}</span>
      </div>
      <div class="id-keywords">
        {% for kw in movie.identity_keywords[:3] %}
        <span class="id-kw">#{{ kw|lower }}</span>
        {% endfor %}
      </div>
    </div>
    <button type="button" class="fav-btn {% if movie.movie_id in fav_ids %}active{% endif %}" data-fav-btn="{{ movie.movie_id }}">♥</button>
    <a class="poster-overlay" href="/movie/{{ movie.movie_id }}">Xem chi tiết</a>
  </div>
  <div class="movie-card-body">
    <a class="movie-title" href="/movie/{{ movie.movie_id }}" title="{{ movie.title }}">{{ movie.clean_title }}</a>
    <div class="movie-meta">{{ movie.year or 'N/A' }} • {{ movie.genres_vn[:2]|join(' / ') or 'Chưa phân loại' }}</div>
  </div>
  {% if show_remove %}
  <form method="post" action="/favorites/toggle/{{ movie.movie_id }}">
    <input type="hidden" name="next" value="/favorites">
    <button class="btn-remove" type="submit">Bỏ yêu thích</button>
  </form>
  {% endif %}
</article>
{% endmacro %}
"""

    HOME_HTML = r"""{% extends "base.html" %}
{% from "macros.html" import movie_card %}
{% block title %}KRYZON — Trang chủ{% endblock %}
{% block content %}
{% if slides %}
<section class="hero-frame">
  <div class="hero-slides">
    {% for slide in slides %}
    <div class="hero-slide {% if loop.first %}active{% endif %}">
      <div class="hero-content">
        <span class="hero-badge">PHIM NỔI BẬT #{{ loop.index }}</span>
        <h1 class="hero-title">{{ slide.title_main }} <span>{{ slide.title_accent }}</span></h1>
        <p class="hero-desc">{{ slide.description }}</p>
        <div class="hero-stats">
          <span>⭐ Ratings: {{ slide.rating10 }}/10</span>
          <span>⏱ Duration: {{ slide.duration }}</span>
          <span>📅 Release: {{ slide.year }}</span>
        </div>
        <div class="hero-buttons">
          <a class="btn-primary" href="/movie/{{ slide.movie.movie_id }}">▶ WATCH MOVIE</a>
          <a class="btn-outline" href="/movie/{{ slide.movie.movie_id }}">VIEW DETAILS</a>
        </div>
      </div>
      <div class="hero-art">
        <div class="hero-identity">
          <div class="hi-top">
            <span class="hi-id">{{ slide.movie.identity_id }}</span>
            <span class="hi-genre-pill">{{ slide.movie.primary_genre_vn }}</span>
          </div>
          <div class="hi-initials">{{ slide.movie.poster_initials }}</div>
          <div class="hi-title">{{ slide.movie.clean_title }}</div>
          <div class="hi-row">
            <span class="hi-label">Mã định danh</span>
            <span class="hi-value">#{{ slide.movie.identity_id_padded }}</span>
          </div>
          <div class="hi-row">
            <span class="hi-label">Thể loại</span>
            <span class="hi-value">{{ slide.movie.genres_vn[:3]|join(', ') }}</span>
          </div>
          <div class="hi-row">
            <span class="hi-label">Đánh giá</span>
            <span class="hi-value">⭐ {{ slide.rating10 }}/10</span>
          </div>
          <div class="hi-row">
            <span class="hi-label">Hành vi</span>
            <span class="hi-value">{{ "{:,}".format(slide.movie.rating_count) }} lượt</span>
          </div>
          <div class="hi-row">
            <span class="hi-label">Từ khóa</span>
            <span class="hi-value hi-kws">
              {% for kw in slide.movie.identity_keywords[:3] %}
              <span class="hi-kw">#{{ kw }}</span>
              {% endfor %}
            </span>
          </div>
        </div>
      </div>
    </div>
    {% endfor %}
  </div>
  <div class="hero-dots">
    {% for slide in slides %}<button type="button" class="hero-dot {% if loop.first %}active{% endif %}"></button>{% endfor %}
  </div>
</section>
{% endif %}
<section class="section">
  <div class="section-head">
    <h2 class="section-title">Phim <span>mới</span></h2>
    <a class="see-all" href="/movies?sort=year_desc">Xem tất cả →</a>
  </div>
  <div class="movie-grid">{% for movie in new_movies %}{{ movie_card(movie, fav_ids) }}{% endfor %}</div>
</section>
<section class="section">
  <div class="section-head">
    <h2 class="section-title">Phim <span>hot</span></h2>
    <a class="see-all" href="/movies?sort=count_desc">Xem tất cả →</a>
  </div>
  <div class="movie-grid">{% for movie in hot_movies %}{{ movie_card(movie, fav_ids) }}{% endfor %}</div>
</section>
<section class="section">
  <div class="section-head">
    <h2 class="section-title">Khám phá theo <span>12 thể loại</span></h2>
    <a class="see-all" href="/genres">Tất cả thể loại →</a>
  </div>
  <div class="genre-grid">
    {% for g in genres %}
    <a class="genre-card" href="/genres/{{ g.url }}">
      <h3>{{ g.vn }}</h3>
      <div class="raw">{{ g.name }}</div>
      <div class="count">{{ g.count }} phim</div>
    </a>
    {% endfor %}
  </div>
</section>
{% endblock %}
"""

    MOVIES_HTML = r"""{% extends "base.html" %}
{% block title %}Danh sách phim — KRYZON{% endblock %}
{% block content %}
<div class="page-head">
  <div>
    <h1 class="page-title">Danh sách <span>phim</span></h1>
    <div class="page-sub">{{ total }} kết quả (tổng 9.742 phim)</div>
  </div>
</div>
<form class="filter-bar" method="get" action="/movies">
  <input name="q" value="{{ q }}" placeholder="Tìm theo tên phim...">
  <select name="genre">
    <option value="">Tất cả thể loại</option>
    {% for g in genres %}
    <option value="{{ g.slug }}" {% if g.slug == selected_genre %}selected{% endif %}>{{ g.vn }} ({{ g.count }})</option>
    {% endfor %}
  </select>
  <select name="sort">
    <option value="count_desc" {% if sort == 'count_desc' %}selected{% endif %}>Nhiều lượt đánh giá</option>
    <option value="rating_desc" {% if sort == 'rating_desc' %}selected{% endif %}>Điểm cao nhất</option>
    <option value="year_desc" {% if sort == 'year_desc' %}selected{% endif %}>Năm mới nhất</option>
    <option value="year_asc" {% if sort == 'year_asc' %}selected{% endif %}>Năm cũ nhất</option>
    <option value="title_asc" {% if sort == 'title_asc' %}selected{% endif %}>Tên A → Z</option>
    <option value="title_desc" {% if sort == 'title_desc' %}selected{% endif %}>Tên Z → A</option>
  </select>
  <button class="btn-primary small" type="submit">Lọc</button>
  <a class="btn-outline small" href="/movies" style="border-color:var(--light);color:var(--dark)">Xóa lọc</a>
</form>
{% if movies %}
<div class="data-table-wrap">
  <table class="data-table">
    <thead>
      <tr>
        <th>Phim</th>
        <th>Thể loại (12 nhóm)</th>
        <th>Điểm TB</th>
        <th>Lượt đánh giá</th>
        <th>Thời lượng</th>
        <th>Tags</th>
        <th>Liên kết</th>
        <th>Hành động</th>
      </tr>
    </thead>
    <tbody>
      {% for m in movies %}
      <tr>
        <td>
          <div class="table-title-cell">
            <div class="mini-identity" style="--p-bg1:{{ m.poster_bg1 }}; --p-bg2:{{ m.poster_bg2 }};">
              <span class="mi-code">#{{ m.movie_id }}</span>
              <span class="mi-initials">{{ m.poster_initials }}</span>
              <span class="mi-genre">{{ m.primary_genre_vn }}</span>
            </div>
            <div>
              <a href="/movie/{{ m.movie_id }}">{{ m.clean_title }}</a>
              <div class="table-sub">ID #{{ m.identity_id_padded }} · {{ m.year or 'N/A' }}</div>
            </div>
          </div>
        </td>
        <td>
          {% for c in m.categories %}<a class="genre-chip" href="/genres/{{ c.slug }}">{{ c.vn }}</a>{% endfor %}
          <div class="table-sub">{{ m.genres_list[:4]|join(', ') }}</div>
        </td>
        <td>
          <strong style="color:var(--primary)">{{ "%.2f"|format(m.average_rating or 0) }}/5</strong>
          <div class="table-sub">⭐ {{ "%.1f"|format(m.rating10 or 0) }}/10</div>
        </td>
        <td>{{ "{:,}".format(m.rating_count or 0) }}</td>
        <td>{{ m.duration_label }}</td>
        <td>
          {% for t in m.tags[:6] %}<span class="tag-chip">{{ t }}</span>{% endfor %}
          {% if not m.tags %}<span class="table-sub">—</span>{% endif %}
        </td>
        <td>
          {% if m.imdb_id %}<a class="link-chip" href="https://www.imdb.com/title/tt{{ m.imdb_id }}" target="_blank" rel="noopener">IMDb</a>{% endif %}
          {% if m.tmdb_id %}<a class="link-chip" href="https://www.themoviedb.org/movie/{{ m.tmdb_id }}" target="_blank" rel="noopener">TMDb</a>{% endif %}
        </td>
        <td>
          <div class="action-btns">
            <a class="btn-outline-small" href="/movie/{{ m.movie_id }}">Chi tiết</a>
            <button type="button" class="fav-btn table-fav {% if m.movie_id in fav_ids %}active{% endif %}" data-fav-btn="{{ m.movie_id }}">♥</button>
          </div>
        </td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</div>
{% if total_pages > 1 %}
<div class="pagination">
  <a class="page-link {% if page <= 1 %}disabled{% endif %}" href="?q={{ q }}&genre={{ selected_genre }}&sort={{ sort }}&page={{ page - 1 }}">‹</a>
  {% for p in page_numbers %}
    {% if p is none %}<span class="page-ellipsis">…</span>
    {% else %}<a class="page-link {% if p == page %}active{% endif %}" href="?q={{ q }}&genre={{ selected_genre }}&sort={{ sort }}&page={{ p }}">{{ p }}</a>{% endif %}
  {% endfor %}
  <a class="page-link {% if page >= total_pages %}disabled{% endif %}" href="?q={{ q }}&genre={{ selected_genre }}&sort={{ sort }}&page={{ page + 1 }}">›</a>
</div>
{% endif %}
{% else %}
<div class="empty-box">
  <h2>Không tìm thấy phim</h2>
  <p>Thử thay đổi bộ lọc hoặc từ khóa.</p>
</div>
{% endif %}
{% endblock %}
"""

    GENRE_DETAIL_HTML = r"""{% extends "base.html" %}
{% from "macros.html" import movie_card %}
{% block title %}{{ category.vn }} — KRYZON{% endblock %}
{% block content %}
<a class="back-link" href="/genres">← Tất cả thể loại</a>
<div class="page-head">
  <div>
    <h1 class="page-title">{{ category.vn }}</h1>
    <div class="page-sub">{{ category.name }} · {{ total }} phim</div>
  </div>
</div>
{% if movies %}
<div class="movie-grid">{% for movie in movies %}{{ movie_card(movie, fav_ids) }}{% endfor %}</div>
{% if total_pages > 1 %}
<div class="pagination">
  <a class="page-link {% if page <= 1 %}disabled{% endif %}" href="?page={{ page - 1 }}">‹</a>
  {% for p in page_numbers %}
    {% if p is none %}<span class="page-ellipsis">…</span>
    {% else %}<a class="page-link {% if p == page %}active{% endif %}" href="?page={{ p }}">{{ p }}</a>{% endif %}
  {% endfor %}
  <a class="page-link {% if page >= total_pages %}disabled{% endif %}" href="?page={{ page + 1 }}">›</a>
</div>
{% endif %}
{% else %}
<div class="empty-box"><h2>Chưa có phim</h2></div>
{% endif %}
{% endblock %}
"""

    GENRES_HTML = r"""{% extends "base.html" %}
{% block title %}Thể loại — KRYZON{% endblock %}
{% block content %}
<div class="page-head">
  <div>
    <h1 class="page-title">12 <span>thể loại</span></h1>
    <div class="page-sub">Khám phá theo từng nhóm thể loại — một phim có thể thuộc nhiều nhóm</div>
  </div>
</div>
<div class="genre-grid">
  {% for g in genres %}
  <a class="genre-card" href="/genres/{{ g.url }}">
    <h3>{{ g.vn }}</h3>
    <div class="raw">{{ g.name }}</div>
    <div class="count">{{ g.count }} phim</div>
  </a>
  {% endfor %}
</div>
{% endblock %}
"""

    MOVIE_DETAIL_HTML = r"""{% extends "base.html" %}
{% from "macros.html" import movie_card %}
{% block title %}{{ movie.clean_title }} — KRYZON{% endblock %}
{% block content %}
<a class="back-link" href="/movies">← Danh sách phim</a>
<section class="detail-header">
  <div class="detail-identity" style="--p-bg1:{{ movie.poster_bg1 }}; --p-bg2:{{ movie.poster_bg2 }};">
    <div class="di-top">
      <span class="di-id">{{ movie.identity_id }}</span>
      <span class="di-genre">{{ movie.primary_genre_vn }}</span>
    </div>
    <div class="di-initials">{{ movie.poster_initials }}</div>
    <div class="di-title">{{ movie.clean_title }}</div>
    <div class="di-stats">
      <div class="di-stat">
        <span class="di-stat-label">Mã định danh</span>
        <span class="di-stat-value">#{{ movie.identity_id_padded }}</span>
      </div>
      <div class="di-stat">
        <span class="di-stat-label">Thể loại</span>
        <span class="di-stat-value">{{ movie.genres_vn[:3]|join(', ') }}</span>
      </div>
      <div class="di-stat">
        <span class="di-stat-label">Đánh giá</span>
        <span class="di-stat-value">⭐ {{ "%.1f"|format(movie.rating10 or 0) }}/10</span>
      </div>
      <div class="di-stat">
        <span class="di-stat-label">Hành vi</span>
        <span class="di-stat-value">{{ "{:,}".format(movie.rating_count or 0) }} lượt</span>
      </div>
      <div class="di-stat">
        <span class="di-stat-label">Từ khóa</span>
        <span class="di-stat-value">
          {% for kw in movie.identity_keywords[:4] %}
          <span class="di-kw">#{{ kw }}</span>
          {% endfor %}
        </span>
      </div>
    </div>
  </div>
  <div class="detail-info">
    <h1>{{ movie.clean_title }}</h1>
    <div class="detail-meta-row">
      <span class="detail-rating">⭐ {{ "%.1f"|format(movie.rating10 or 0) }}/10</span>
      <span>{{ "%.2f"|format(movie.average_rating or 0) }}/5</span>
      <span>{{ "{:,}".format(movie.rating_count or 0) }} lượt đánh giá</span>
      <span>{{ movie.year or 'N/A' }}</span>
      <span>{{ movie.duration_label }}</span>
    </div>
    <div class="detail-tags">
      {% for c in movie.categories %}<a class="genre-chip" href="/genres/{{ c.slug }}">{{ c.vn }}</a>{% endfor %}
    </div>
    <p class="detail-synopsis">{{ movie.synopsis }}</p>
    {% if movie.tags %}
    <div class="detail-tags">{% for t in movie.tags %}<span class="tag-chip">{{ t }}</span>{% endfor %}</div>
    {% endif %}
    <div class="detail-actions">
      <button type="button" class="fav-btn detail-fav-btn {% if movie.movie_id in fav_ids %}active{% endif %}" data-fav-btn="{{ movie.movie_id }}">
        ♥ {% if movie.movie_id in fav_ids %}Đã yêu thích{% else %}Yêu thích{% endif %}
      </button>
      {% if movie.imdb_id %}<a class="btn-primary small" href="https://www.imdb.com/title/tt{{ movie.imdb_id }}" target="_blank" rel="noopener">IMDb</a>{% endif %}
      {% if movie.tmdb_id %}<a class="btn-outline small" style="border-color:var(--primary);color:var(--primary)" href="https://www.themoviedb.org/movie/{{ movie.tmdb_id }}" target="_blank" rel="noopener">TMDb</a>{% endif %}
    </div>
  </div>
</section>
{% if similar %}
<section class="section">
  <div class="section-head">
    <h2 class="section-title">Phim <span>tương tự</span></h2>
  </div>
  <div class="movie-grid">
    {% for s in similar %}{{ movie_card(s, fav_ids) }}{% endfor %}
  </div>
</section>
{% endif %}
{% endblock %}
"""

    SEARCH_HTML = r"""{% extends "base.html" %}
{% from "macros.html" import movie_card %}
{% block title %}Tìm kiếm — KRYZON{% endblock %}
{% block content %}
<div class="page-head">
  <div>
    <h1 class="page-title">Tìm <span>kiếm</span></h1>
    <div class="page-sub">{{ total }} kết quả{% if q %} cho "{{ q }}"{% endif %}</div>
  </div>
</div>
<form class="filter-bar" method="get" action="/search">
  <input name="q" value="{{ q }}" placeholder="Nhập tên phim...">
  <button class="btn-primary small" type="submit">Tìm</button>
</form>
{% if movies %}
<div class="movie-grid">{% for movie in movies %}{{ movie_card(movie, fav_ids) }}{% endfor %}</div>
{% else %}
<div class="empty-box"><h2>Không có kết quả</h2><p>Thử từ khóa khác.</p></div>
{% endif %}
{% endblock %}
"""

    FAVORITES_HTML = r"""{% extends "base.html" %}
{% from "macros.html" import movie_card %}
{% block title %}Yêu thích — KRYZON{% endblock %}
{% block content %}
<div class="page-head">
  <div>
    <h1 class="page-title">Phim <span>yêu thích</span></h1>
    <div class="page-sub">{{ movies|length }} phim đã lưu</div>
  </div>
</div>
{% if movies %}
<div class="movie-grid">{% for movie in movies %}{{ movie_card(movie, fav_ids, show_remove=true) }}{% endfor %}</div>
{% else %}
<div class="empty-box">
  <h2>Chưa có phim yêu thích</h2>
  <p>Nhấn ♥ trên phim để lưu vào danh sách.</p>
</div>
{% endif %}
{% endblock %}
"""

    LOGIN_HTML = r"""{% extends "base.html" %}
{% block title %}Đăng nhập — KRYZON{% endblock %}
{% block content %}
<div class="auth-wrap">
  <div class="auth-card">
    <h1>Đăng nhập</h1>
    <div class="sub">Chào mừng trở lại KRYZON. Vui lòng đăng nhập để tiếp tục.</div>
    {% if registered %}
    <div class="form-success">Đăng ký thành công! Vui lòng đăng nhập để vào website.</div>
    {% endif %}
    {% if error %}<div class="form-error">{{ error }}</div>{% endif %}
    <form method="post" action="/login">
      <input type="hidden" name="next" value="{{ next_url }}">
      <div class="form-group"><label>Tên đăng nhập</label>
        <input name="username" value="{{ username }}" required autofocus></div>
      <div class="form-group"><label>Mật khẩu</label>
        <input name="password" type="password" required></div>
      <button class="btn-primary wide" type="submit">ĐĂNG NHẬP</button>
    </form>
    <div class="auth-alt">Chưa có tài khoản? <a href="/register">Đăng ký ngay</a></div>
  </div>
</div>
{% endblock %}
"""

    REGISTER_HTML = r"""{% extends "base.html" %}
{% block title %}Đăng ký — KRYZON{% endblock %}
{% block content %}
<div class="auth-wrap">
  <div class="auth-card">
    <h1>Đăng ký tài khoản</h1>
    <div class="sub">Bước 1/2 — Tạo tài khoản mới. Sau khi đăng ký, bạn sẽ được chuyển đến trang đăng nhập.</div>
    {% if error %}<div class="form-error">{{ error }}</div>{% endif %}
    <form method="post" action="/register">
      <div class="form-group"><label>Tên đăng nhập</label>
        <input name="username" value="{{ username }}" required autofocus minlength="3" placeholder="Ít nhất 3 ký tự"></div>
      <div class="form-group"><label>Mật khẩu</label>
        <input name="password" type="password" required minlength="6" placeholder="Ít nhất 6 ký tự"></div>
      <div class="form-group"><label>Xác nhận mật khẩu</label>
        <input name="password_confirm" type="password" required minlength="6"></div>
      <button class="btn-primary wide" type="submit">ĐĂNG KÝ</button>
    </form>
    <div class="auth-alt">Đã có tài khoản? <a href="/login">Đăng nhập</a></div>
  </div>
</div>
{% endblock %}
"""

    ACCOUNT_HTML = r"""{% extends "base.html" %}
{% block title %}Tài khoản — KRYZON{% endblock %}
{% block content %}
<div class="page-head"><div><h1 class="page-title">Tài <span>khoản</span></h1></div></div>
<div class="account-grid">
  <div class="panel">
    <h3>Thông tin</h3>
    <div class="info-row"><span>Tên đăng nhập</span><strong>{{ current_user.username }}</strong></div>
    <div class="info-row"><span>Ngày tạo</span><strong>{{ current_user.created_at or '—' }}</strong></div>
    <div class="info-row"><span>Phim yêu thích</span><strong>{{ fav_count }}</strong></div>
    <form method="post" action="/logout" style="margin-top:16px">
      <button class="btn-primary wide" type="submit">ĐĂNG XUẤT</button>
    </form>
  </div>
  <div class="panel">
    <h3>Đổi mật khẩu</h3>
    {% if pw_error %}<div class="form-error">{{ pw_error }}</div>{% endif %}
    {% if pw_success %}<div class="form-success">{{ pw_success }}</div>{% endif %}
    <form method="post" action="/account/change-password">
      <div class="form-group"><label>Mật khẩu hiện tại</label>
        <input name="current_pw" type="password" required></div>
      <div class="form-group"><label>Mật khẩu mới</label>
        <input name="new_pw" type="password" required minlength="6"></div>
      <button class="btn-primary wide" type="submit">Đổi mật khẩu</button>
    </form>
  </div>
</div>
{% endblock %}
"""

    templates = {
        "base.html": BASE_HTML, "macros.html": MACROS_HTML,
        "home.html": HOME_HTML, "movies.html": MOVIES_HTML,
        "genres.html": GENRES_HTML, "genre_detail.html": GENRE_DETAIL_HTML,
        "movie_detail.html": MOVIE_DETAIL_HTML, "search.html": SEARCH_HTML,
        "favorites.html": FAVORITES_HTML, "login.html": LOGIN_HTML,
        "register.html": REGISTER_HTML, "account.html": ACCOUNT_HTML,
    }
    env = Environment(loader=DictLoader(templates), autoescape=True)

    app = FastAPI(title="KRYZON MovieMatch")

    # ---- Auth gate ----
    class AuthGateMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            path = request.url.path
            public = {"/login", "/register", "/health", "/favicon.ico"}
            if path in public or path.startswith("/static/"):
                return await call_next(request)
            token = request.cookies.get("mm_session")
            if token and parse_session_token(token):
                return await call_next(request)
            if path.startswith("/api/"):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            known = request.cookies.get("mm_known") == "1"
            target = "/login" if known else "/register"
            nxt = path + (("?" + request.url.query) if request.url.query else "")
            if nxt and nxt != "/":
                target += f"?next={quote(nxt)}"
            return RedirectResponse(target, status_code=303)

    app.add_middleware(AuthGateMiddleware)

    def render(request, template_name, **context):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            fav_ids = set(get_favorite_ids_ordered(db, cu)) if cu else set()
            genres = get_categories_cached(db)
            context.setdefault("current_user", cu)
            context.setdefault("fav_ids", fav_ids)
            context.setdefault("fav_count", len(fav_ids))
            context.setdefault("genres", genres)
            context.setdefault("nav_genres", [
                {"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres])
            context.setdefault("header_q", "")
            context.setdefault("request", request)
            tpl = env.get_template(template_name)
            return HTMLResponse(tpl.render(**context))
        finally:
            db.close()

    # ---- Public ----
    @app.get("/health")
    def health():
        return {"status": "ok", "db_ready": RUNTIME["db_ready"]}

    # ---- Register ----
    @app.get("/register")
    def register_get(request: Request, next: str = Query("")):
        db = SessionLocal()
        try:
            if get_current_user(request, db):
                return RedirectResponse("/", status_code=303)
        finally:
            db.close()
        return render(request, "register.html", username="", error=None)

    @app.post("/register")
    def register_post(request: Request, username: str = Form(...),
                      password: str = Form(...),
                      password_confirm: str = Form(...)):
        db = SessionLocal()
        try:
            if len(username.strip()) < 3:
                return render(request, "register.html", username=username,
                              error="Tên đăng nhập phải có ít nhất 3 ký tự.")
            if password != password_confirm:
                return render(request, "register.html", username=username,
                              error="Mật khẩu xác nhận không khớp.")
            if len(password) < 6:
                return render(request, "register.html", username=username,
                              error="Mật khẩu phải có ít nhất 6 ký tự.")
            user, err = create_user_account(db, username, password)
            if err:
                return render(request, "register.html", username=username, error=err)
        finally:
            db.close()
        resp = RedirectResponse("/login?registered=1", status_code=303)
        resp.set_cookie("mm_known", "1", max_age=365 * 24 * 3600,
                        httponly=False, samesite="lax")
        return resp

    # ---- Login ----
    @app.get("/login")
    def login_get(request: Request, registered: int = Query(0), next: str = Query("")):
        db = SessionLocal()
        try:
            if get_current_user(request, db):
                return RedirectResponse("/", status_code=303)
        finally:
            db.close()
        return render(request, "login.html", username="", error=None,
                      registered=bool(registered), next_url=safe_next(next))

    @app.post("/login")
    def login_post(request: Request, username: str = Form(...),
                   password: str = Form(...), next: str = Form("/")):
        db = SessionLocal()
        try:
            user = authenticate_user(db, username, password)
            if not user:
                return render(request, "login.html", username=username,
                              error="Tên đăng nhập hoặc mật khẩu không đúng. Nếu chưa có tài khoản, hãy đăng ký trước.",
                              registered=False, next_url=safe_next(next))
        finally:
            db.close()
        token = make_session_token(user["user_id"], user["username"])
        resp = RedirectResponse(safe_next(next), status_code=303)
        resp.set_cookie("mm_session", token, max_age=7 * 24 * 3600,
                        httponly=True, samesite="lax")
        resp.set_cookie("mm_known", "1", max_age=365 * 24 * 3600,
                        httponly=False, samesite="lax")
        return resp

    # ---- Logout ----
    @app.post("/logout")
    def logout_post():
        resp = RedirectResponse("/login", status_code=303)
        resp.delete_cookie("mm_session")
        return resp

    # ---- Home ----
    @app.get("/")
    def home(request: Request):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            hot, _ = list_movies_service(db, sort="count_desc", page=1, page_size=12)
            new, _ = list_movies_service(db, sort="year_desc", page=1, page_size=12)
            slides = []
            for hid in [122912, 2571, 58559, 79132, 109487]:
                m = get_movie_service(db, hid)
                if not m:
                    continue
                t_main, t_acc = split_hero_title(m["title"])
                slides.append({
                    "movie": m, "title_main": t_main, "title_accent": t_acc,
                    "description": m["synopsis"],
                    "rating10": "%.1f" % (m["rating10"] or 0),
                    "duration": m["duration_label"],
                    "year": m["year"] or "N/A",
                })
            tpl = env.get_template("home.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", slides=slides, new_movies=new, hot_movies=hot,
            ))
        finally:
            db.close()

    # ---- Movies list ----
    @app.get("/movies")
    def movies_page(request: Request, q: str = Query(""), genre: str = Query(""),
                    sort: str = Query("count_desc"), page: int = Query(1)):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            page_size = 24
            movies, total = list_movies_service(db, q=q, category_slug=genre,
                                                sort=sort, page=page, page_size=page_size)
            total_pages = max(1, (total + page_size - 1) // page_size)
            tpl = env.get_template("movies.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", movies=movies, total=total, q=q,
                selected_genre=genre, sort=sort, page=page,
                total_pages=total_pages,
                page_numbers=pagination_pages(page, total_pages),
            ))
        finally:
            db.close()

    # ---- Genres ----
    @app.get("/genres")
    def genres_page(request: Request):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            tpl = env.get_template("genres.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="",
            ))
        finally:
            db.close()

    @app.get("/genres/{slug}")
    def genre_detail_page(slug: str, request: Request, page: int = Query(1)):
        db = SessionLocal()
        try:
            cat = CATEGORY_BY_SLUG.get(slug)
            if not cat:
                return RedirectResponse("/genres", status_code=303)
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            page_size = 24
            movies, total = list_movies_service(db, category_slug=slug, sort="count_desc",
                                                page=page, page_size=page_size)
            total_pages = max(1, (total + page_size - 1) // page_size)
            cat_info = next((g for g in genres if g["slug"] == slug), cat)
            tpl = env.get_template("genre_detail.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", category=cat_info, movies=movies, total=total,
                page=page, total_pages=total_pages,
                page_numbers=pagination_pages(page, total_pages),
            ))
        finally:
            db.close()

    # ---- Movie detail ----
    @app.get("/movie/{movie_id}")
    def movie_detail_page(movie_id: int, request: Request):
        db = SessionLocal()
        try:
            movie = get_movie_service(db, movie_id)
            if not movie:
                return RedirectResponse("/movies", status_code=303)
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            similar = get_similar_service(db, movie_id, limit=12)
            tpl = env.get_template("movie_detail.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", movie=movie, similar=similar,
            ))
        finally:
            db.close()

    # ---- Search ----
    @app.get("/search")
    def search_page(request: Request, q: str = Query("")):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_ids = set(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            movies, total = list_movies_service(db, q=q, sort="count_desc",
                                                page=1, page_size=48)
            tpl = env.get_template("search.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q=q, movies=movies, total=total, q=q,
            ))
        finally:
            db.close()

    # ---- Favorites ----
    @app.get("/favorites")
    def favorites_page(request: Request):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login?next=/favorites", status_code=303)
            fav_ids_list = get_favorite_ids_ordered(db, cu)
            fav_ids = set(fav_ids_list)
            genres = get_categories_cached(db)
            movies = get_movies_by_ids_service(db, fav_ids_list)
            tpl = env.get_template("favorites.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=fav_ids,
                fav_count=len(fav_ids), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", movies=movies,
            ))
        finally:
            db.close()

    @app.post("/favorites/toggle/{movie_id}")
    def favorite_toggle_form(movie_id: int, request: Request, next: str = Form("/")):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            toggle_favorite_service(db, cu, movie_id)
            return RedirectResponse(safe_next(next), status_code=303)
        finally:
            db.close()

    @app.post("/api/favorites/toggle/{movie_id}")
    def favorite_toggle_api(movie_id: int, request: Request):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            favorited, cnt = toggle_favorite_service(db, cu, movie_id)
            return {"favorited": favorited, "count": cnt}
        finally:
            db.close()

    # ---- Account ----
    @app.get("/account")
    def account_page(request: Request):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            fav_count = len(get_favorite_ids_ordered(db, cu))
            genres = get_categories_cached(db)
            tpl = env.get_template("account.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=set(),
                fav_count=fav_count, genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", pw_error=None, pw_success=None,
            ))
        finally:
            db.close()

    @app.post("/account/change-password")
    def account_change_pw(request: Request, current_pw: str = Form(...),
                           new_pw: str = Form(...)):
        db = SessionLocal()
        try:
            cu = get_current_user(request, db)
            if not cu:
                return RedirectResponse("/login", status_code=303)
            if len(new_pw) < 6:
                err = "Mật khẩu mới phải có ít nhất 6 ký tự."
            else:
                err = change_password_service(db, cu, current_pw, new_pw)
            genres = get_categories_cached(db)
            tpl = env.get_template("account.html")
            return HTMLResponse(tpl.render(
                request=request, current_user=cu, fav_ids=set(),
                fav_count=len(get_favorite_ids_ordered(db, cu)), genres=genres,
                nav_genres=[{"url": g["slug"], "vn": g["vn"], "count": g["count"]} for g in genres],
                header_q="", pw_error=err,
                pw_success=None if err else "Đổi mật khẩu thành công.",
            ))
        finally:
            db.close()

    return app


# ============================================================================
# MODULE-LEVEL ASGI APP (for uvicorn / Render)
# ============================================================================
_SKIP_APP_CREATION = len(sys.argv) >= 2 and sys.argv[1] in ("build", "load")

if _SKIP_APP_CREATION:
    app = None
else:
    app = create_app()


def main():
    global app
    if len(sys.argv) < 2:
        print("Usage: python appmovie.py [build|load|serve]")
        return
    cmd = sys.argv[1]
    if cmd == "build":
        build_pipeline()
    elif cmd == "load":
        load_db()
    elif cmd == "serve":
        if app is None:
            app = create_app()
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
    else:
        print(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()

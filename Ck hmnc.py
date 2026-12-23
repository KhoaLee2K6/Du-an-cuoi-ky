"""
Central Portfolio Hub — Lê Tự Đăng Khoa
========================================
Kiến trúc mô đun (decoupled, dễ bảo trì & mở rộng):

  [M1] CONFIG & REGISTRY   — metadata sinh viên, danh sách dự án, env
  [M2] AUTH MODULE         — SQLite users + PBKDF2 + sessions + lockout + audit
  [M3] HUB DB MODULE       — access log, health history (SQLite độc lập)
  [M4] HEALTH PROBER       — async, cached, non-blocking probes
  [M5] FASTAPI ROUTES      — UI, auth, registry, dashboard, SSO validate
  [M6] HTML TEMPLATES      — homepage + login page

Nguyên tắc thiết kế:
  • Mỗi module chỉ phụ thuộc qua hợp đồng rõ ràng (hàm/endpoint).
  • Auth có thể nâng cấp thành service riêng (Redis/Postgres) mà không
    ảnh hưởng module khác — chỉ đổi implement get_session/authenticate.
  • Health Prober có cache + async → không chặn request khác.
  • Các dự án DA1–DA4 chỉ cần gọi /api/auth/validate để dùng chung SSO.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

# ==============================================================
# [M1] CONFIG & PROJECT REGISTRY
# ==============================================================
STUDENT_NAME      = "Lê Tự Đăng Khoa"
STUDENT_ID        = "3110524017"
STUDENT_CLASS     = "24CKDL"
INSTRUCTOR_NAME   = "Phan Trần Đức Minh"
DEPARTMENT_NAME   = "Toán - Tin"
MAJOR_NAME        = "Khoa học dữ liệu"
UNIVERSITY_NAME   = "Trường Đại học Sư phạm - Đại học Đà Nẵng"

# --- Security / DB config -------------------------------------
AUTH_DB_PATH       = os.environ.get("HUB_AUTH_DB", "auth.db")
HUB_DB_PATH        = os.environ.get("HUB_DB", "hub.db")
SESSION_COOKIE     = "hub_session"
SESSION_TTL_HOURS  = int(os.environ.get("HUB_SESSION_TTL_HOURS", "24"))
MAX_FAILED_LOGINS  = int(os.environ.get("HUB_MAX_FAILED", "5"))
LOCKOUT_MINUTES    = int(os.environ.get("HUB_LOCKOUT_MINUTES", "15"))
PBKDF2_ITERATIONS  = 200_000
DEFAULT_ADMIN_USER = os.environ.get("HUB_ADMIN_USER", "admin")
DEFAULT_ADMIN_PASS = os.environ.get("HUB_ADMIN_PASS", "Admin@123")
ALLOW_REGISTRATION = os.environ.get("HUB_ALLOW_REGISTER", "1") == "1"
# Nếu chạy trên cùng domain cha (vd .onrender.com) có thể set để SSO cookie
HUB_COOKIE_DOMAIN  = os.environ.get("HUB_COOKIE_DOMAIN") or None
HEALTH_TTL_SECONDS = int(os.environ.get("HUB_HEALTH_TTL", "45"))

# --- Registry 4 dự án -----------------------------------------
PROJECTS: List[Dict[str, Any]] = [
    {
        "id": "da1-iris",
        "code": "DA1",
        "title": "Iris Flowers Classifier",
        "subtitle": "Phân loại hoa Iris bằng SVM",
        "description": (
            "Ứng dụng phân loại 3 loài hoa Iris (setosa, versicolor, virginica) từ 4 đặc trưng "
            "kích thước đài/cánh. Giao diện trực quan với thanh trượt, biểu đồ xác suất, "
            "mô phỏng cụm trung tâm 2D và lịch sử dự đoán."
        ),
        "url":        "https://iris-fastapi-1-ihz8.onrender.com",
        "health_url": "https://iris-fastapi-1-ihz8.onrender.com/",
        "tech":     ["FastAPI", "SVM", "Chart.js", "Tailwind"],
        "features": [
            "4 thanh trượt đặc trưng kích thước",
            "Biểu đồ xác suất 3 loài (%)",
            "Mô phỏng 2D cụm trung tâm",
            "Lịch sử dự đoán phiên làm việc",
        ],
        "icon":     "🌸",
        "color":    "#8b5cf6",
        "gradient": "from-violet-500 to-purple-600",
    },
    {
        "id": "da2-cancer",
        "code": "DA2",
        "title": "Breast Cancer Analytics",
        "subtitle": "Chẩn đoán ung thư vú & phân tích sống còn",
        "description": (
            "Dashboard phân tích sống còn bệnh nhân ung thư vú kèm mô hình SVM chẩn đoán 30 đặc trưng "
            "tế bào. Tích hợp xác thực SQL nội bộ, so sánh 4 mô hình ML "
            "(Logistic/RandomForest/GBDT/DecisionTree) và đường cong Kaplan-Meier."
        ),
        "url":        "https://breast-cancer-1-wcxr.onrender.com",
        "health_url": "https://breast-cancer-1-wcxr.onrender.com/health",
        "tech":     ["FastAPI", "SQLite Auth", "SVM", "Kaplan-Meier", "Chart.js"],
        "features": [
            "Xác thực SQL + session cookie",
            "Chẩn đoán 30 đặc trưng tế bào",
            "So sánh 4 mô hình ML + AUC/ROC",
            "Kaplan-Meier & ma trận tương quan",
        ],
        "icon":     "🎗️",
        "color":    "#ec4899",
        "gradient": "from-pink-500 to-rose-600",
    },
    {
        "id": "da3-air",
        "code": "DA3",
        "title": "Air Quality Forecast",
        "subtitle": "Dự báo chất lượng không khí",
        "description": (
            "Hệ thống dự báo chất lượng không khí theo thời gian với các mô hình chuỗi thời gian. "
            "Theo dõi chỉ số AQI, nồng độ PM2.5 và xu hướng ô nhiễm theo giờ/ngày."
        ),
        "url":        "https://air-forecast.onrender.com",
        "health_url": "https://air-forecast.onrender.com/",
        "tech":     ["FastAPI", "Time Series", "ML Forecast", "Dashboard"],
        "features": [
            "Dự báo AQI đa bước thời gian",
            "Phân tích PM2.5 & xu hướng",
            "Biểu đồ trực quan theo giờ",
            "Cảnh báo theo ngưỡng an toàn",
        ],
        "icon":     "🌬️",
        "color":    "#06b6d4",
        "gradient": "from-cyan-500 to-sky-600",
    },
    {
        "id": "da4-movie",
        "code": "DA4",
        "title": "Movie Match",
        "subtitle": "Gợi ý phim thông minh",
        "description": (
            "Hệ thống gợi ý phim dựa trên sở thích người dùng với collaborative filtering và "
            "content-based filtering. Khám phá phim mới theo gu cá nhân, đánh giá và phản hồi."
        ),
        "url":        "https://movie-match-w4o0.onrender.com",
        "health_url": "https://movie-match-w4o0.onrender.com/",
        "tech":     ["FastAPI", "Recommender", "Collaborative Filtering", "UI"],
        "features": [
            "Gợi ý cá nhân hóa theo gu",
            "Tìm kiếm theo thể loại",
            "Đánh giá & phản hồi người dùng",
            "Đề xuất phim tương tự",
        ],
        "icon":     "🎬",
        "color":    "#f59e0b",
        "gradient": "from-amber-500 to-orange-600",
    },
]


# ==============================================================
# [M2] CENTRALIZED AUTH MODULE (SQLite + PBKDF2 + sessions)
# ==============================================================
SQL_CREATE_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash   TEXT    NOT NULL,
    full_name       TEXT    DEFAULT '',
    role            TEXT    NOT NULL DEFAULT 'student',
    is_active       INTEGER NOT NULL DEFAULT 1,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    TEXT,
    created_at      TEXT    NOT NULL,
    last_login_at   TEXT
);
"""

SQL_CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    token       TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    ip          TEXT,
    user_agent  TEXT,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_sess_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sess_exp  ON sessions(expires_at);
"""

SQL_CREATE_AUTH_AUDIT = """
CREATE TABLE IF NOT EXISTS auth_audit (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT,
    ip         TEXT,
    user_agent TEXT,
    success    INTEGER NOT NULL,
    reason     TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_user ON auth_audit(username);
CREATE INDEX IF NOT EXISTS idx_audit_time ON auth_audit(created_at);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def auth_db():
    conn = sqlite3.connect(AUTH_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def hash_password(password: str) -> str:
    if not password or len(password) < 6:
        raise ValueError("Mật khẩu phải có ít nhất 6 ký tự.")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_hex, hash_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters)
        )
        return secrets.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False


def init_auth_db() -> None:
    with auth_db() as conn:
        conn.executescript(SQL_CREATE_USERS)
        conn.executescript(SQL_CREATE_SESSIONS)
        conn.executescript(SQL_CREATE_AUTH_AUDIT)
        row = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        if row["c"] == 0:
            conn.execute(
                "INSERT INTO users (username, password_hash, full_name, role, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (DEFAULT_ADMIN_USER, hash_password(DEFAULT_ADMIN_PASS),
                 STUDENT_NAME, "admin", _now_iso()),
            )
            print(f"[AUTH] Seeded default admin: {DEFAULT_ADMIN_USER} / {DEFAULT_ADMIN_PASS}")


def audit_auth(username: Optional[str], ip: Optional[str], ua: Optional[str],
               success: bool, reason: str = "") -> None:
    try:
        with auth_db() as conn:
            conn.execute(
                "INSERT INTO auth_audit (username, ip, user_agent, success, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (username or "", ip or "", (ua or "")[:300], 1 if success else 0,
                 reason[:200], _now_iso()),
            )
    except Exception as exc:
        print(f"[AUDIT] {exc}")


def authenticate(username: str, password: str, ip: str, ua: str) -> Dict[str, Any]:
    with auth_db() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, full_name, role, is_active, "
            "       failed_attempts, locked_until "
            "FROM users WHERE username = ? COLLATE NOCASE",
            (username,),
        ).fetchone()

        if row is None:
            audit_auth(username, ip, ua, False, "user_not_found")
            return {"ok": False, "reason": "Tên đăng nhập hoặc mật khẩu không đúng."}

        if not row["is_active"]:
            audit_auth(username, ip, ua, False, "inactive")
            return {"ok": False, "reason": "Tài khoản đã bị vô hiệu hoá."}

        lu = row["locked_until"]
        if lu:
            try:
                dt = datetime.fromisoformat(lu)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) < dt:
                    mins = int((dt - datetime.now(timezone.utc)).total_seconds() // 60) + 1
                    audit_auth(username, ip, ua, False, "locked")
                    return {"ok": False,
                            "reason": f"Tài khoản tạm khoá. Thử lại sau {mins} phút."}
            except Exception:
                pass

        if not verify_password(password, row["password_hash"]):
            failed = row["failed_attempts"] + 1
            new_lock = None
            if failed >= MAX_FAILED_LOGINS:
                new_lock = (datetime.now(timezone.utc)
                            + timedelta(minutes=LOCKOUT_MINUTES)).isoformat(timespec="seconds")
            conn.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                (failed, new_lock, row["id"]),
            )
            audit_auth(username, ip, ua, False, "bad_password")
            if new_lock:
                return {"ok": False,
                        "reason": f"Sai mật khẩu quá {MAX_FAILED_LOGINS} lần. "
                                  f"Tài khoản bị khoá {LOCKOUT_MINUTES} phút."}
            return {"ok": False, "reason": "Tên đăng nhập hoặc mật khẩu không đúng."}

        conn.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = NULL, "
            "                 last_login_at = ? WHERE id = ?",
            (_now_iso(), row["id"]),
        )
        audit_auth(username, ip, ua, True, "ok")
        return {
            "ok": True,
            "user": {"id": row["id"], "username": row["username"],
                     "full_name": row["full_name"], "role": row["role"]},
        }


def create_session(user_id: int, ip: str, ua: str) -> str:
    token = secrets.token_urlsafe(48)
    expires = (datetime.now(timezone.utc)
               + timedelta(hours=SESSION_TTL_HOURS)).isoformat(timespec="seconds")
    with auth_db() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, ip, user_agent, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (token, user_id, ip or "", (ua or "")[:300], _now_iso(), expires),
        )
    return token


def get_session(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    with auth_db() as conn:
        row = conn.execute(
            "SELECT s.token, s.expires_at, u.id AS user_id, u.username, "
            "       u.full_name, u.role, u.is_active "
            "FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token = ?",
            (token,),
        ).fetchone()
        if row is None:
            return None
        try:
            exp = datetime.fromisoformat(row["expires_at"])
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) >= exp:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                return None
        except Exception:
            return None
        if not row["is_active"]:
            return None
        return {"user_id": row["user_id"], "username": row["username"],
                "full_name": row["full_name"], "role": row["role"], "token": row["token"]}


def revoke_session(token: Optional[str]) -> None:
    if not token:
        return
    with auth_db() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def cleanup_expired_sessions() -> None:
    try:
        with auth_db() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (_now_iso(),))
    except Exception:
        pass


# ==============================================================
# [M3] HUB DB MODULE (độc lập — access log + health history)
# ==============================================================
SQL_CREATE_PROJECT_ACCESS = """
CREATE TABLE IF NOT EXISTS project_access (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    user_id    INTEGER,
    username   TEXT,
    ip         TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_access_pid  ON project_access(project_id);
CREATE INDEX IF NOT EXISTS idx_access_time ON project_access(created_at);
"""

SQL_CREATE_HEALTH_LOG = """
CREATE TABLE IF NOT EXISTS health_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id  TEXT NOT NULL,
    ok          INTEGER NOT NULL,
    status_code INTEGER,
    latency_ms  REAL,
    checked_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_health_pid ON health_log(project_id, checked_at);
"""


@contextmanager
def hub_db():
    conn = sqlite3.connect(HUB_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_hub_db() -> None:
    with hub_db() as conn:
        conn.executescript(SQL_CREATE_PROJECT_ACCESS)
        conn.executescript(SQL_CREATE_HEALTH_LOG)


def log_project_access(project_id: str, session: Optional[Dict[str, Any]],
                       ip: str) -> None:
    try:
        with hub_db() as conn:
            conn.execute(
                "INSERT INTO project_access (project_id, user_id, username, ip, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id,
                 session["user_id"] if session else None,
                 session["username"] if session else None,
                 ip or "", _now_iso()),
            )
    except Exception as exc:
        print(f"[ACCESS LOG] {exc}")


def log_health(project_id: str, ok: bool, status_code: int, latency_ms: float) -> None:
    try:
        with hub_db() as conn:
            conn.execute(
                "INSERT INTO health_log (project_id, ok, status_code, latency_ms, checked_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (project_id, 1 if ok else 0, int(status_code or 0),
                 float(latency_ms or 0.0), _now_iso()),
            )
    except Exception as exc:
        print(f"[HEALTH LOG] {exc}")


# ==============================================================
# [M4] HEALTH PROBER — async, cached TTL, non-blocking
# ==============================================================
_health_cache: Dict[str, Dict[str, Any]] = {}


async def probe_project(project: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    """Probe 1 project bất đồng bộ. Parse JSON nếu content-type là JSON."""
    loop = asyncio.get_event_loop()

    def _sync() -> Dict[str, Any]:
        t0 = time.time()
        try:
            req = urllib.request.Request(
                project["health_url"],
                method="GET",
                headers={"User-Agent": "HubHealthProbe/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(4096)
                latency = round((time.time() - t0) * 1000, 1)
                ct = (resp.headers.get("content-type") or "").lower()
                meta: Dict[str, Any] = {}
                if "json" in ct:
                    try:
                        meta = json.loads(raw.decode("utf-8", "ignore"))
                    except Exception:
                        meta = {}
                return {
                    "ok": 200 <= resp.status < 400,
                    "status": int(resp.status),
                    "latency_ms": latency,
                    "content_type": ct,
                    "meta": meta,
                }
        except urllib.error.HTTPError as e:
            return {"ok": False, "status": int(e.code),
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "error": str(e)}
        except Exception as e:
            return {"ok": False, "status": 0,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "error": str(e)}

    return await loop.run_in_executor(None, _sync)


async def get_project_health(project_id: str, force: bool = False) -> Dict[str, Any]:
    project = next((p for p in PROJECTS if p["id"] == project_id), None)
    if project is None:
        return {"project_id": project_id, "ok": False, "status": 0,
                "latency_ms": 0, "error": "unknown project"}
    cache = _health_cache.get(project_id)
    now = time.time()
    if cache and not force and (now - cache["_ts"] < HEALTH_TTL_SECONDS):
        return cache
    result = await probe_project(project)
    result["project_id"] = project_id
    result["_ts"] = now
    # Ghi log health (chỉ khi force hoặc trạng thái đổi)
    changed = (cache is None) or (cache.get("ok") != result.get("ok"))
    if force or changed:
        log_health(project_id, result["ok"], result.get("status", 0),
                   result.get("latency_ms", 0))
    _health_cache[project_id] = result
    return result


async def get_all_health(force: bool = False) -> Dict[str, Dict[str, Any]]:
    tasks = [get_project_health(p["id"], force=force) for p in PROJECTS]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    out: Dict[str, Dict[str, Any]] = {}
    for p, r in zip(PROJECTS, results):
        if isinstance(r, Exception):
            out[p["id"]] = {"project_id": p["id"], "ok": False, "status": 0,
                            "latency_ms": 0, "error": str(r)}
        else:
            out[p["id"]] = r
    return out


# ==============================================================
# [M5] FASTAPI APP + SCHEMAS + ROUTES
# ==============================================================
class LoginPayload(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=200)


class RegisterPayload(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=200)
    full_name: str = ""


app = FastAPI(
    title="Central Portfolio Hub — Lê Tự Đăng Khoa",
    description="Hub giới thiệu bản thân + 4 dự án ML (DA1–DA4) với SSO và health monitoring.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_auth_db()
    init_hub_db()
    cleanup_expired_sessions()
    print("[HUB] Ready. Projects:")
    for p in PROJECTS:
        print(f"  • {p['code']}  {p['title']}  →  {p['url']}")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _current_session(request: Request) -> Optional[Dict[str, Any]]:
    token = request.cookies.get(SESSION_COOKIE)
    return get_session(token)


# -- Auth middleware: cho phép public routes, chặn API riêng tư ------------
PUBLIC_PATHS = {
    "/", "/login",
    "/api/auth/login", "/api/auth/register", "/api/auth/logout",
    "/api/auth/me", "/api/auth/validate",
    "/api/projects", "/api/projects/health",
    "/api/dashboard", "/health",
    "/favicon.ico", "/docs", "/openapi.json", "/redoc",
}


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    request.state.user = _current_session(request)

    if path in PUBLIC_PATHS or path.startswith("/static"):
        return await call_next(request)
    if path.startswith("/api/access/"):
        return await call_next(request)  # cho phép log access ẩn danh
    if path.startswith("/api/"):
        if not request.state.user:
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


# ---- Auth endpoints -----------------------------------------------------
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if _current_session(request):
        return RedirectResponse("/", status_code=302)
    return LOGIN_TEMPLATE


@app.post("/api/auth/login")
def api_login(payload: LoginPayload, request: Request, response: Response):
    ip = _client_ip(request)
    ua = request.headers.get("user-agent", "")
    result = authenticate(payload.username, payload.password, ip, ua)
    if not result["ok"]:
        raise HTTPException(status_code=401, detail=result["reason"])
    user = result["user"]
    token = create_session(user["id"], ip, ua)
    cookie_kwargs: Dict[str, Any] = dict(
        key=SESSION_COOKIE, value=token,
        max_age=SESSION_TTL_HOURS * 3600,
        httponly=True, samesite="lax", secure=False, path="/",
    )
    if HUB_COOKIE_DOMAIN:
        cookie_kwargs["domain"] = HUB_COOKIE_DOMAIN
    response.set_cookie(**cookie_kwargs)
    return {"ok": True, "user": user}


@app.post("/api/auth/register")
def api_register(payload: RegisterPayload, request: Request):
    if not ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="Chức năng đăng ký đã bị tắt.")
    if not payload.username.replace("_", "").replace(".", "").isalnum():
        raise HTTPException(status_code=400, detail="Username chỉ gồm chữ, số, '_', '.'.")
    try:
        pw_hash = hash_password(payload.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        with auth_db() as conn:
            exists = conn.execute(
                "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                (payload.username,),
            ).fetchone()
            if exists:
                raise HTTPException(status_code=409, detail="Username đã tồn tại.")
            conn.execute(
                "INSERT INTO users (username, password_hash, full_name, role, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (payload.username, pw_hash,
                 payload.full_name or payload.username, "student", _now_iso()),
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo tài khoản: {exc}")
    audit_auth(payload.username, _client_ip(request),
               request.headers.get("user-agent", ""), False, "registered")
    return {"ok": True, "message": "Đăng ký thành công. Vui lòng đăng nhập."}


@app.post("/api/auth/logout")
def api_logout(request: Request, response: Response):
    revoke_session(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def api_me(request: Request):
    session = getattr(request.state, "user", None) or _current_session(request)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"user": {"id": session["user_id"], "username": session["username"],
                     "full_name": session["full_name"], "role": session["role"]}}


@app.get("/api/auth/validate")
def api_auth_validate(request: Request, token: Optional[str] = Query(None)):
    """
    Introspection endpoint — các dự án DA1–DA4 có thể gọi để xác thực session
    tập trung. Hỗ trợ 3 nguồn token:
      • Cookie `hub_session` (nếu cùng domain cha — SSO)
      • Header `X-Hub-Token`
      • Header `Authorization: Bearer <token>`
      • Query `?token=...`
    """
    tok = token or request.cookies.get(SESSION_COOKIE)
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
    hub_tok = request.headers.get("x-hub-token")
    if hub_tok:
        tok = hub_tok
    session = get_session(tok)
    if not session:
        return {"valid": False, "user": None}
    return {
        "valid": True,
        "user": {
            "id": session["user_id"],
            "username": session["username"],
            "full_name": session["full_name"],
            "role": session["role"],
        },
    }


# ---- Hub endpoints ------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "central-hub",
        "student": STUDENT_NAME,
        "projects_registered": len(PROJECTS),
        "auth_db": AUTH_DB_PATH,
        "hub_db": HUB_DB_PATH,
    }


@app.get("/api/projects")
async def api_projects(force: bool = Query(False)):
    health_map = await get_all_health(force=force)
    out = []
    for p in PROJECTS:
        h = health_map.get(p["id"], {})
        out.append({
            **p,
            "health": {
                "ok": h.get("ok", False),
                "status": h.get("status", 0),
                "latency_ms": h.get("latency_ms", 0),
                "meta": h.get("meta", {}),
                "error": h.get("error"),
            },
        })
    return {"projects": out, "ts": time.time()}


@app.get("/api/projects/health")
async def api_projects_health(force: bool = Query(False)):
    health_map = await get_all_health(force=force)
    return {"health": health_map, "ts": time.time()}


@app.post("/api/access/{project_id}")
def api_log_access(project_id: str, request: Request):
    if not any(p["id"] == project_id for p in PROJECTS):
        raise HTTPException(status_code=404, detail="Project không tồn tại.")
    session = getattr(request.state, "user", None) or _current_session(request)
    log_project_access(project_id, session, _client_ip(request))
    return {"ok": True}


@app.get("/api/dashboard")
async def api_dashboard():
    health_map = await get_all_health()
    online = sum(1 for h in health_map.values() if h.get("ok"))
    latencies = [h.get("latency_ms", 0) for h in health_map.values()
                 if h.get("ok") and h.get("latency_ms")]
    avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    with hub_db() as conn:
        total_access = conn.execute("SELECT COUNT(*) c FROM project_access").fetchone()["c"]
        recent_access = [dict(r) for r in conn.execute(
            "SELECT project_id, username, ip, created_at "
            "FROM project_access ORDER BY id DESC LIMIT 10"
        ).fetchall()]
        per_project = {r["project_id"]: r["c"] for r in conn.execute(
            "SELECT project_id, COUNT(*) c FROM project_access GROUP BY project_id"
        ).fetchall()}

    with auth_db() as conn:
        total_users = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"]

    return {
        "projects_total": len(PROJECTS),
        "projects_online": online,
        "projects_offline": len(PROJECTS) - online,
        "avg_latency_ms": avg_lat,
        "total_access": int(total_access),
        "total_users": int(total_users),
        "per_project_access": per_project,
        "recent_access": recent_access,
        "health": health_map,
    }


@app.get("/api/audit/recent")
def api_audit_recent(request: Request):
    session = getattr(request.state, "user", None)
    if not session:
        raise HTTPException(status_code=401, detail="Unauthorized")
    with auth_db() as conn:
        auths = [dict(r) for r in conn.execute(
            "SELECT username, ip, success, reason, created_at "
            "FROM auth_audit ORDER BY id DESC LIMIT 30"
        ).fetchall()]
    with hub_db() as conn:
        accesses = [dict(r) for r in conn.execute(
            "SELECT project_id, username, ip, created_at "
            "FROM project_access ORDER BY id DESC LIMIT 30"
        ).fetchall()]
    return {"auth_audit": auths, "project_access": accesses}


@app.get("/api/users")
def api_users(request: Request):
    session = getattr(request.state, "user", None)
    if not session or session["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    with auth_db() as conn:
        users = [dict(r) for r in conn.execute(
            "SELECT id, username, full_name, role, is_active, created_at, last_login_at "
            "FROM users ORDER BY id"
        ).fetchall()]
    return {"users": users}


@app.get("/", response_class=HTMLResponse)
def homepage():
    return render_homepage()


# ==============================================================
# [M6] HTML TEMPLATES — homepage + login
# ==============================================================
def _project_card_html(p: Dict[str, Any]) -> str:
    tech_chips = "".join(
        f'<span class="chip">{t}</span>' for t in p["tech"]
    )
    feats = "".join(
        f'<li><span class="dot" style="background:{p["color"]}"></span>{f}</li>'
        for f in p["features"]
    )
    return f'''
    <article class="project-card" data-project-id="{p['id']}" style="--accent: {p['color']}">
        <div class="flex items-start justify-between gap-2">
            <span class="code-badge">{p['code']}</span>
            <span class="status-badge inline-flex items-center gap-1.5 text-xs font-semibold"
                  data-status="{p['id']}">
                <span class="status-dot checking"></span>
                <span class="status-text text-slate-500 dark:text-slate-400">Đang kiểm tra…</span>
            </span>
        </div>
        <div class="text-4xl">{p['icon']}</div>
        <h3 class="text-lg font-extrabold font-serif" style="color:{p['color']}">{p['title']}</h3>
        <p class="text-xs font-semibold text-slate-700 dark:text-slate-300 -mt-1">{p['subtitle']}</p>
        <p class="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">{p['description']}</p>
        <ul class="feature-list">{feats}</ul>
        <div class="flex flex-wrap gap-1.5">{tech_chips}</div>
        <a class="open-btn" href="{p['url']}" target="_blank" rel="noopener"
           onclick="logAccess('{p['id']}', event)">
            Mở ứng dụng <span>↗</span>
        </a>
    </article>
    '''


def render_homepage() -> str:
    cards = "".join(_project_card_html(p) for p in PROJECTS)
    projects_json = json.dumps(PROJECTS, ensure_ascii=False)
    html = HTML_TEMPLATE
    replacements = {
        "{{STUDENT_NAME}}": STUDENT_NAME,
        "{{STUDENT_ID}}": STUDENT_ID,
        "{{STUDENT_CLASS}}": STUDENT_CLASS,
        "{{INSTRUCTOR_NAME}}": INSTRUCTOR_NAME,
        "{{DEPARTMENT_NAME}}": DEPARTMENT_NAME,
        "{{MAJOR_NAME}}": MAJOR_NAME,
        "{{UNIVERSITY_NAME}}": UNIVERSITY_NAME,
        "{{PROJECT_CARDS}}": cards,
        "{{PROJECTS_JSON}}": projects_json,
        "{{PROJECT_COUNT}}": str(len(PROJECTS)),
    }
    for k, v in replacements.items():
        html = html.replace(k, v)
    return html


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI/ML Hub · {{STUDENT_NAME}}</title>
<script src="https://cdn.tailwindcss.com"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,800;1,400&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<script>
tailwind.config = {
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        sans: ['Plus Jakarta Sans', 'sans-serif'],
        serif: ['Playfair Display', 'serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
    },
  },
}
</script>
<style>
  :root {
    --bg-1: #f8fafc; --bg-2: #eef2ff; --bg-3: #fef3c7;
    --card: rgba(255,255,255,0.75);
    --card-border: rgba(255,255,255,0.9);
    --text: #0f172a; --muted: #64748b;
  }
  html.dark {
    --bg-1: #020617; --bg-2: #0b132b; --bg-3: #1c2541;
    --card: rgba(15,23,42,0.75);
    --card-border: rgba(255,255,255,0.1);
    --text: #f1f5f9; --muted: #94a3b8;
  }
  html, body { color: var(--text); }
  body {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 50%, var(--bg-3) 100%);
    background-attachment: fixed;
    min-height: 100vh;
    overflow-x: hidden;
    padding-bottom: 64px;
  }
  .glass {
    background: var(--card);
    backdrop-filter: blur(20px);
    border: 1px solid var(--card-border);
  }
  .project-card {
    background: var(--card);
    backdrop-filter: blur(20px);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 22px;
    transition: all 0.35s cubic-bezier(0.25, 1, 0.5, 1);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .project-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px;
    background: var(--accent, #10b981); opacity: 0.85;
  }
  .project-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 25px 50px -12px rgba(0,0,0,0.25);
    border-color: var(--accent, #10b981);
  }
  .status-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #94a3b8; display: inline-block; transition: background 0.3s;
  }
  .status-dot.online   { background: #10b981; box-shadow: 0 0 0 4px rgba(16,185,129,0.2); animation: pulse 2s infinite; }
  .status-dot.offline  { background: #ef4444; }
  .status-dot.checking { background: #f59e0b; animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.45; } }
  .chip {
    display: inline-block; padding: 4px 10px; border-radius: 9999px;
    font-size: 10.5px; font-weight: 600;
    background: rgba(16,185,129,0.1); color: #059669;
    border: 1px solid rgba(16,185,129,0.25);
    font-family: 'JetBrains Mono', monospace;
  }
  html.dark .chip {
    background: rgba(99,102,241,0.15); color: #a5b4fc;
    border-color: rgba(99,102,241,0.3);
  }
  .code-badge {
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
    padding: 4px 10px; border-radius: 8px;
    background: var(--accent, #10b981); color: white;
    letter-spacing: 0.05em;
  }
  .open-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    padding: 11px 18px; border-radius: 14px;
    background: var(--accent, #10b981); color: white;
    font-weight: 700; font-size: 13px; text-decoration: none;
    transition: all 0.25s; margin-top: auto;
  }
  .open-btn:hover {
    filter: brightness(1.1); transform: translateY(-2px);
    box-shadow: 0 10px 20px -5px var(--accent, #10b981);
  }
  .feature-list {
    list-style: none; padding: 0; margin: 0;
    display: flex; flex-direction: column; gap: 5px;
    font-size: 11.5px; color: var(--muted);
  }
  .feature-list li { display: flex; align-items: flex-start; gap: 8px; }
  .feature-list .dot { width: 6px; height: 6px; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
  #bg-particles { position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden; }
  .particle {
    position: absolute; border-radius: 50%; opacity: 0.35;
    animation: float linear infinite;
  }
  @keyframes float {
    0%   { transform: translateY(105vh) scale(0.4); opacity: 0; }
    10%  { opacity: 0.45; }
    90%  { opacity: 0.45; }
    100% { transform: translateY(-10vh) scale(1.3); opacity: 0; }
  }
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(0,0,0,0.6);
    backdrop-filter: blur(4px); z-index: 1000;
    display: none; align-items: center; justify-content: center; padding: 16px;
  }
  .modal-backdrop.show { display: flex; }
  .modal {
    background: var(--card); backdrop-filter: blur(20px);
    border: 1px solid var(--card-border); border-radius: 24px;
    padding: 28px; max-width: 420px; width: 100%;
  }
  input {
    width: 100%; padding: 12px 14px; border-radius: 12px;
    border: 1px solid rgba(100,116,139,0.3);
    background: rgba(255,255,255,0.6); color: var(--text);
    font-size: 14px; transition: border 0.2s;
  }
  html.dark input { background: rgba(15,23,42,0.6); }
  input:focus { outline: none; border-color: #10b981; }
  .btn-primary {
    width: 100%; padding: 12px; border-radius: 12px;
    background: linear-gradient(135deg, #10b981, #059669);
    color: white; font-weight: 700; font-size: 14px;
    cursor: pointer; border: none; transition: all 0.25s;
  }
  .btn-primary:hover { filter: brightness(1.1); transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .marquee {
    position: fixed; bottom: 0; left: 0; right: 0;
    background: var(--card); backdrop-filter: blur(12px);
    border-top: 1px solid var(--card-border); z-index: 100; overflow: hidden;
  }
  .marquee-track { display: flex; width: max-content; animation: scroll 32s linear infinite; }
  .marquee-item { padding: 9px 26px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }
  @keyframes scroll { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
  .arch-line {
    display: flex; align-items: center; justify-content: center;
    color: var(--muted); font-size: 11px; gap: 6px;
  }
</style>
</head>
<body>

<div id="bg-particles"></div>

<!-- NAV -->
<nav class="sticky top-0 z-50 glass border-b" style="border-color: var(--card-border);">
  <div class="max-w-6xl mx-auto px-4 py-3 flex items-center justify-between gap-2">
    <a href="/" class="flex items-center gap-2 font-extrabold text-sm">
      <span class="text-lg">🌐</span>
      <span>AI/ML Hub</span>
    </a>
    <div class="hidden md:flex items-center gap-1 text-xs font-semibold">
      <a href="#projects" class="px-3 py-1.5 rounded-lg hover:bg-emerald-100/50 dark:hover:bg-slate-800 transition">Dự án</a>
      <a href="#architecture" class="px-3 py-1.5 rounded-lg hover:bg-emerald-100/50 dark:hover:bg-slate-800 transition">Kiến trúc</a>
      <a href="#dashboard" class="px-3 py-1.5 rounded-lg hover:bg-emerald-100/50 dark:hover:bg-slate-800 transition">Bảng điều khiển</a>
    </div>
    <div class="flex items-center gap-2">
      <button onclick="toggleTheme()" class="px-2.5 py-1.5 rounded-lg glass text-xs font-semibold">
        <span id="themeIcon">☀️</span>
      </button>
      <div id="authArea" class="flex items-center gap-2"></div>
    </div>
  </div>
</nav>

<main class="max-w-6xl mx-auto px-4 py-8 space-y-12 relative z-10">

  <!-- HERO -->
  <section class="glass rounded-3xl p-8 md:p-10 relative overflow-hidden">
    <div class="absolute -top-20 -right-20 w-64 h-64 rounded-full opacity-20 blur-3xl"
         style="background: radial-gradient(circle, #10b981, transparent);"></div>
    <div class="absolute -bottom-20 -left-20 w-64 h-64 rounded-full opacity-20 blur-3xl"
         style="background: radial-gradient(circle, #6366f1, transparent);"></div>
    <div class="relative grid md:grid-cols-3 gap-6 items-center">
      <div class="md:col-span-2 space-y-3">
        <span class="inline-flex items-center gap-1.5 px-3 py-1 text-[11px] font-semibold bg-emerald-100/80 dark:bg-indigo-950/80 text-emerald-900 dark:text-indigo-200 border border-emerald-300/60 dark:border-indigo-700/60 rounded-full">
          ✨ Machine Learning · FastAPI · Analytics · Recommender
        </span>
        <h1 class="text-3xl md:text-5xl font-extrabold font-serif leading-tight">
          Xin chào, tôi là <span style="color:#10b981">{{STUDENT_NAME}}</span>
        </h1>
        <p class="text-sm md:text-base text-slate-600 dark:text-slate-300 leading-relaxed max-w-xl">
          Sinh viên ngành <b>{{MAJOR_NAME}}</b> tại <b>{{UNIVERSITY_NAME}}</b>.
          Đây là trung tâm giới thiệu và điều phối 4 dự án học máy đã triển khai trên nền tảng cloud.
        </p>
        <div class="flex flex-wrap gap-2 pt-1">
          <a href="#projects" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-white text-xs font-bold shadow-lg transition hover:-translate-y-0.5"
             style="background: linear-gradient(135deg,#10b981,#059669)">
            Khám phá 4 dự án ➔
          </a>
          <a href="/docs" target="_blank" class="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl glass text-xs font-bold transition hover:-translate-y-0.5">
            📖 Tài liệu API
          </a>
        </div>
      </div>
      <div class="glass rounded-2xl p-5 space-y-2 text-xs font-medium">
        <div class="text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-bold mb-2">Thông tin sinh viên</div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">👤 Họ tên</span><span class="font-bold">{{STUDENT_NAME}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">🆔 MSSV</span><span class="font-mono font-bold">{{STUDENT_ID}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">🏫 Lớp</span><span class="font-mono font-bold">{{STUDENT_CLASS}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">👨‍🏫 GVHD</span><span class="font-bold">{{INSTRUCTOR_NAME}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">🏢 Khoa</span><span class="font-bold">{{DEPARTMENT_NAME}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">🎓 Ngành</span><span class="font-bold">{{MAJOR_NAME}}</span></div>
        <div class="flex justify-between"><span class="text-slate-500 dark:text-slate-400">🏛️ Trường</span><span class="font-bold text-right text-[10px]">{{UNIVERSITY_NAME}}</span></div>
      </div>
    </div>
  </section>

  <!-- STATS STRIP -->
  <section class="grid grid-cols-2 md:grid-cols-4 gap-3">
    <div class="glass rounded-2xl p-4 text-center">
      <div class="text-2xl font-extrabold font-serif" style="color:#10b981">{{PROJECT_COUNT}}</div>
      <div class="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Dự án ML</div>
    </div>
    <div class="glass rounded-2xl p-4 text-center">
      <div class="text-2xl font-extrabold font-serif" style="color:#06b6d4" id="statOnline">–</div>
      <div class="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Đang online</div>
    </div>
    <div class="glass rounded-2xl p-4 text-center">
      <div class="text-2xl font-extrabold font-serif" style="color:#f59e0b" id="statLatency">–</div>
      <div class="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Latency TB (ms)</div>
    </div>
    <div class="glass rounded-2xl p-4 text-center">
      <div class="text-2xl font-extrabold font-serif" style="color:#ec4899" id="statAccess">–</div>
      <div class="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">Lượt truy cập</div>
    </div>
  </section>

  <!-- PROJECTS -->
  <section id="projects" class="space-y-4">
    <div class="flex items-end justify-between">
      <div>
        <h2 class="text-2xl md:text-3xl font-extrabold font-serif">Bốn dự án học máy</h2>
        <p class="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Nhấp vào <b>Mở ứng dụng</b> để truy cập trực tiếp. Trạng thái được kiểm tra tự động.
        </p>
      </div>
      <button onclick="refreshHealth(true)" class="px-3 py-1.5 rounded-lg glass text-xs font-semibold hover:bg-emerald-100/50 dark:hover:bg-slate-800 transition">
        🔄 Làm mới
      </button>
    </div>
    <div class="grid md:grid-cols-2 gap-5">
      {{PROJECT_CARDS}}
    </div>
  </section>

  <!-- ARCHITECTURE -->
  <section id="architecture" class="glass rounded-3xl p-6 md:p-8 space-y-5">
    <div>
      <h2 class="text-2xl md:text-3xl font-extrabold font-serif">Kiến trúc hệ thống</h2>
      <p class="text-xs text-slate-500 dark:text-slate-400 mt-1">
        Mô đun hóa · Xác thực tập trung · CSDL độc lập · Health monitoring bất đồng bộ
      </p>
    </div>

    <div class="grid md:grid-cols-3 gap-4">
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#10b981">M1 · CONFIG &amp; REGISTRY</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">Khai báo metadata sinh viên + danh sách 4 dự án (URL, health URL, tech stack, màu sắc, mô tả).</p>
      </div>
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#6366f1">M2 · AUTH (SQLite)</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">PBKDF2-200k, session token, lockout 15′ sau 5 lần sai, audit log, introspection endpoint cho SSO.</p>
      </div>
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#f59e0b">M3 · HUB DB (độc lập)</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">Lưu <code>project_access</code> + <code>health_log</code>. Không trộn với DB từng dự án.</p>
      </div>
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#06b6d4">M4 · HEALTH PROBER</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">Probe bất đồng bộ, cache TTL 45s, tự động fallback timeout → không chặn request khác.</p>
      </div>
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#ec4899">M5 · FASTAPI ROUTES</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">/api/auth/*, /api/projects, /api/dashboard, /api/access/{id}, /api/audit/recent.</p>
      </div>
      <div class="glass rounded-2xl p-4 space-y-2">
        <div class="text-[10px] font-mono font-bold uppercase tracking-wider" style="color:#8b5cf6">M6 · TEMPLATES</div>
        <p class="text-xs text-slate-600 dark:text-slate-400">HTML render server-side; JS chỉ bổ sung health check + auth — giảm tải đường truyền.</p>
      </div>
    </div>

    <div class="glass rounded-2xl p-5 font-mono text-[10.5px] leading-relaxed overflow-x-auto">
<pre style="color: var(--muted); margin:0;">┌──────────────────────────────────────────────────────────────┐
│   USER BROWSER                                                │
└──────────────────────────┬───────────────────────────────────┘
                           │ HTTPS
                           ▼
┌──────────────────────────────────────────────────────────────┐
│   CENTRAL HUB (FastAPI)                                       │
│  ┌──────────┐  ┌───────────┐  ┌──────────────┐               │
│  │  AUTH    │  │ REGISTRY  │  │ HEALTH PROBE │               │
│  └────┬─────┘  └─────┬─────┘  └──────┬───────┘               │
│       │              │               │                        │
│  ┌────▼────┐    ┌────▼─────┐         │                        │
│  │auth.db  │    │ hub.db   │         │                        │
│  │(users,  │    │(access,  │         │                        │
│  │sessions,│    │health)   │         │                        │
│  │audit)   │    └──────────┘         │                        │
│  └─────────┘                          │                        │
└───────────────────────────────────────┼───────────────────────┘
                                        │  async probes (cached)
        ┌────────────┬──────────────────┼────────────┬────────────┐
        ▼            ▼                  ▼            ▼            ▼
   ┌────────┐  ┌──────────┐      ┌────────┐   ┌────────┐
   │  DA1   │  │  DA2     │      │  DA3   │   │  DA4   │
   │ Iris   │  │ Cancer   │      │  Air   │   │ Movie  │
   │ FastAPI│  │ FastAPI  │      │FastAPI │   │FastAPI │
   └────────┘  └──────────┘      └────────┘   └────────┘
      ▲              ▲                  ▲            ▲
      └──────────────┴─────── /api/auth/validate ───┘
                     (SSO introspection)</pre>
    </div>

    <div class="glass rounded-2xl p-4 text-xs">
      <div class="font-bold mb-1">🔗 Tích hợp SSO cho các dự án khác</div>
      <p class="text-slate-600 dark:text-slate-400 leading-relaxed">
        Mỗi dự án DA1–DA4 chỉ cần gọi <code class="chip">GET /api/auth/validate</code>
        kèm cookie <code>hub_session</code> (nếu cùng domain cha, vd <code>.onrender.com</code>) hoặc
        header <code>X-Hub-Token</code>. Kết quả trả về <code>{valid, user}</code> — không cần lưu user DB riêng.
      </p>
    </div>
  </section>

  <!-- DASHBOARD -->
  <section id="dashboard" class="glass rounded-3xl p-6 md:p-8 space-y-4">
    <div class="flex items-end justify-between flex-wrap gap-2">
      <div>
        <h2 class="text-2xl md:text-3xl font-extrabold font-serif">Bảng điều khiển trực tiếp</h2>
        <p class="text-xs text-slate-500 dark:text-slate-400 mt-1">Trạng thái 4 dự án, lượt truy cập, độ trễ API.</p>
      </div>
      <button onclick="loadDashboard()" class="px-3 py-1.5 rounded-lg glass text-xs font-semibold hover:bg-emerald-100/50 dark:hover:bg-slate-800 transition">
        🔄 Tải lại
      </button>
    </div>
    <div id="dashboardHealth" class="grid md:grid-cols-2 lg:grid-cols-4 gap-3"></div>
    <div class="grid md:grid-cols-2 gap-3">
      <div class="glass rounded-2xl p-4">
        <div class="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">📊 Lượt truy cập theo dự án</div>
        <div id="accessPerProject" class="space-y-2 text-xs"></div>
      </div>
      <div class="glass rounded-2xl p-4">
        <div class="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">🕒 Truy cập gần đây</div>
        <div id="recentAccess" class="space-y-1.5 text-[11px] max-h-44 overflow-y-auto"></div>
      </div>
    </div>
  </section>

  <!-- ADMIN (ẩn nếu chưa login) -->
  <section id="adminPanel" class="hidden glass rounded-3xl p-6 md:p-8 space-y-4">
    <div class="flex items-end justify-between">
      <div>
        <h2 class="text-2xl font-extrabold font-serif">Nhật ký hệ thống</h2>
        <p class="text-xs text-slate-500 dark:text-slate-400 mt-1">Chỉ hiển thị khi đã đăng nhập.</p>
      </div>
      <button onclick="loadAudit()" class="px-3 py-1.5 rounded-lg glass text-xs font-semibold">🔄 Tải lại</button>
    </div>
    <div class="grid md:grid-cols-2 gap-3">
      <div class="glass rounded-2xl p-4">
        <div class="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">🔐 Đăng nhập gần đây</div>
        <div id="authAudit" class="space-y-1.5 text-[11px] max-h-64 overflow-y-auto"></div>
      </div>
      <div class="glass rounded-2xl p-4">
        <div class="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">🚪 Truy cập dự án</div>
        <div id="projectAccessLog" class="space-y-1.5 text-[11px] max-h-64 overflow-y-auto"></div>
      </div>
    </div>
  </section>

  <footer class="text-center text-[11px] text-slate-500 dark:text-slate-400 pb-6">
    © {{STUDENT_NAME}} · {{STUDENT_ID}} · {{STUDENT_CLASS}} · GVHD: {{INSTRUCTOR_NAME}}
  </footer>
</main>

<!-- MARQUEE -->
<div class="marquee">
  <div class="marquee-track">
    <div class="marquee-item">👤 {{STUDENT_NAME}}</div>
    <div class="marquee-item">🆔 {{STUDENT_ID}}</div>
    <div class="marquee-item">🏫 {{STUDENT_CLASS}}</div>
    <div class="marquee-item">👨‍🏫 {{INSTRUCTOR_NAME}}</div>
    <div class="marquee-item">🏢 {{DEPARTMENT_NAME}}</div>
    <div class="marquee-item">🎓 {{MAJOR_NAME}}</div>
    <div class="marquee-item">🏛️ {{UNIVERSITY_NAME}}</div>
    <div class="marquee-item">👤 {{STUDENT_NAME}}</div>
    <div class="marquee-item">🆔 {{STUDENT_ID}}</div>
    <div class="marquee-item">🏫 {{STUDENT_CLASS}}</div>
    <div class="marquee-item">👨‍🏫 {{INSTRUCTOR_NAME}}</div>
    <div class="marquee-item">🏢 {{DEPARTMENT_NAME}}</div>
    <div class="marquee-item">🎓 {{MAJOR_NAME}}</div>
    <div class="marquee-item">🏛️ {{UNIVERSITY_NAME}}</div>
  </div>
</div>

<!-- LOGIN MODAL -->
<div id="loginModal" class="modal-backdrop">
  <div class="modal space-y-4">
    <div class="flex items-center justify-between">
      <h3 class="text-xl font-extrabold font-serif">Đăng nhập</h3>
      <button onclick="closeLogin()" class="text-2xl leading-none text-slate-400 hover:text-slate-600">×</button>
    </div>
    <p class="text-xs text-slate-500 dark:text-slate-400">Dùng tài khoản hub để xem nhật ký & admin panel.</p>
    <div class="space-y-2">
      <input id="loginUser" type="text" placeholder="Tên đăng nhập" autocomplete="username">
      <input id="loginPass" type="password" placeholder="Mật khẩu" autocomplete="current-password">
    </div>
    <button id="loginBtn" class="btn-primary" onclick="doLogin()">Đăng nhập</button>
    <div id="loginMsg" class="text-xs text-rose-500 hidden"></div>
    <div class="text-[10px] text-slate-400 text-center">
      Mặc định: <code class="chip">admin / Admin@123</code>
    </div>
  </div>
</div>

<script>
window.__PROJECTS__ = {{PROJECTS_JSON}};

// ---------- PARTICLES ----------
(function initParticles() {
  const c = document.getElementById('bg-particles');
  const colors = ['#10b981', '#6366f1', '#f59e0b', '#06b6d4', '#ec4899'];
  for (let i = 0; i < 30; i++) {
    const d = document.createElement('div');
    d.className = 'particle';
    const size = Math.random() * 8 + 3;
    d.style.width = size + 'px';
    d.style.height = size + 'px';
    d.style.left = Math.random() * 100 + 'vw';
    d.style.background = colors[Math.floor(Math.random() * colors.length)];
    d.style.animationDuration = (Math.random() * 15 + 12) + 's';
    d.style.animationDelay = (Math.random() * 10) + 's';
    c.appendChild(d);
  }
})();

// ---------- THEME ----------
function toggleTheme() {
  const isDark = document.documentElement.classList.toggle('dark');
  document.getElementById('themeIcon').textContent = isDark ? '🌙' : '☀️';
  localStorage.setItem('hub-theme', isDark ? 'dark' : 'light');
}
if (localStorage.getItem('hub-theme') === 'dark') {
  document.documentElement.classList.add('dark');
  document.getElementById('themeIcon').textContent = '🌙';
}

// ---------- AUTH UI ----------
let currentUser = null;

async function checkAuth() {
  try {
    const r = await fetch('/api/auth/me', { credentials: 'include' });
    if (r.ok) {
      const data = await r.json();
      currentUser = data.user;
    } else {
      currentUser = null;
    }
  } catch (e) { currentUser = null; }
  renderAuthArea();
}

function renderAuthArea() {
  const area = document.getElementById('authArea');
  if (currentUser) {
    area.innerHTML = `
      <div class="flex items-center gap-2 text-xs font-semibold">
        <span class="hidden sm:inline px-3 py-1.5 rounded-lg glass">👤 ${currentUser.username}</span>
        <button onclick="doLogout()" class="px-2.5 py-1.5 rounded-lg glass hover:bg-rose-100/50 dark:hover:bg-rose-900/30 transition">Đăng xuất</button>
      </div>
    `;
    document.getElementById('adminPanel').classList.remove('hidden');
    loadAudit();
  } else {
    area.innerHTML = `
      <button onclick="openLogin()" class="px-3 py-1.5 rounded-lg text-white text-xs font-bold"
              style="background: linear-gradient(135deg,#10b981,#059669)">Đăng nhập</button>
    `;
    document.getElementById('adminPanel').classList.add('hidden');
  }
}

function openLogin() { document.getElementById('loginModal').classList.add('show'); }
function closeLogin() { document.getElementById('loginModal').classList.remove('show'); }

async function doLogin() {
  const btn = document.getElementById('loginBtn');
  const msg = document.getElementById('loginMsg');
  btn.disabled = true; msg.classList.add('hidden');
  try {
    const r = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({
        username: document.getElementById('loginUser').value.trim(),
        password: document.getElementById('loginPass').value,
      }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Đăng nhập thất bại');
    currentUser = data.user;
    closeLogin();
    renderAuthArea();
    loadDashboard();
  } catch (e) {
    msg.textContent = e.message;
    msg.classList.remove('hidden');
  } finally {
    btn.disabled = false;
  }
}

async function doLogout() {
  await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' });
  currentUser = null;
  renderAuthArea();
}

// ---------- PROJECTS / HEALTH ----------
function updateStatusBadge(id, h) {
  const badge = document.querySelector(`[data-status="${id}"]`);
  if (!badge) return;
  const dot = badge.querySelector('.status-dot');
  const text = badge.querySelector('.status-text');
  dot.className = 'status-dot ' + (h.ok ? 'online' : 'offline');
  if (h.ok) {
    text.textContent = `Online · ${h.latency_ms}ms`;
    text.style.color = '#10b981';
  } else {
    text.textContent = `Offline (${h.status || 'lỗi'})`;
    text.style.color = '#ef4444';
  }
}

async function refreshHealth(force = false) {
  try {
    const url = '/api/projects/health' + (force ? '?force=true' : '');
    const r = await fetch(url, { credentials: 'include' });
    const data = await r.json();
    Object.entries(data.health).forEach(([id, h]) => updateStatusBadge(id, h));
    // update stats
    const online = Object.values(data.health).filter(h => h.ok).length;
    const lat = Object.values(data.health).filter(h => h.ok && h.latency_ms)
                      .map(h => h.latency_ms);
    const avg = lat.length ? Math.round(lat.reduce((a,b)=>a+b,0)/lat.length) : 0;
    document.getElementById('statOnline').textContent = `${online}/${Object.keys(data.health).length}`;
    document.getElementById('statLatency').textContent = avg;
  } catch (e) { console.error(e); }
}

async function logAccess(projectId, ev) {
  // Để anchor mở tab mới bình thường; chỉ fire-and-forget log
  try {
    await fetch('/api/access/' + encodeURIComponent(projectId), {
      method: 'POST', credentials: 'include'
    });
  } catch (e) {}
}

// ---------- DASHBOARD ----------
async function loadDashboard() {
  try {
    const r = await fetch('/api/dashboard', { credentials: 'include' });
    const d = await r.json();
    document.getElementById('statAccess').textContent = d.total_access;
    document.getElementById('statOnline').textContent = `${d.projects_online}/${d.projects_total}`;
    document.getElementById('statLatency').textContent = d.avg_latency_ms;

    // health cards
    const grid = document.getElementById('dashboardHealth');
    grid.innerHTML = Object.entries(d.health).map(([id, h]) => {
      const p = window.__PROJECTS__.find(x => x.id === id);
      const ok = h.ok;
      return `
        <div class="glass rounded-2xl p-3.5 space-y-1.5 border-l-4" style="border-left-color:${p ? p.color : '#10b981'}">
          <div class="flex items-center justify-between">
            <span class="font-mono text-[10px] font-bold" style="color:${p ? p.color : '#10b981'}">${p ? p.code : id}</span>
            <span class="status-dot ${ok ? 'online' : 'offline'}"></span>
          </div>
          <div class="text-xs font-bold">${p ? p.icon + ' ' + p.title : id}</div>
          <div class="text-[10px] text-slate-500 dark:text-slate-400 font-mono">
            ${ok ? `HTTP ${h.status} · ${h.latency_ms}ms` : `Lỗi (${h.status || 'timeout'})`}
          </div>
        </div>
      `;
    }).join('');

    // access per project
    const perProj = document.getElementById('accessPerProject');
    const maxVal = Math.max(1, ...Object.values(d.per_project_access || {}));
    const entries = Object.entries(d.per_project_access || {});
    if (entries.length === 0) {
      perProj.innerHTML = '<div class="text-[11px] text-slate-400 italic">Chưa có lượt truy cập nào.</div>';
    } else {
      perProj.innerHTML = entries.map(([pid, count]) => {
        const p = window.__PROJECTS__.find(x => x.id === pid);
        const pct = Math.round((count / maxVal) * 100);
        return `
          <div>
            <div class="flex justify-between text-[11px] mb-0.5">
              <span class="font-semibold">${p ? p.icon + ' ' + p.code : pid}</span>
              <span class="font-mono font-bold" style="color:${p ? p.color : '#10b981'}">${count}</span>
            </div>
            <div class="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
              <div class="h-full rounded-full" style="width:${pct}%; background:${p ? p.color : '#10b981'};"></div>
            </div>
          </div>
        `;
      }).join('');
    }

    // recent access
    const recent = document.getElementById('recentAccess');
    if (!d.recent_access || d.recent_access.length === 0) {
      recent.innerHTML = '<div class="text-[11px] text-slate-400 italic">Chưa có lượt truy cập.</div>';
    } else {
      recent.innerHTML = d.recent_access.map(r => {
        const p = window.__PROJECTS__.find(x => x.id === r.project_id);
        const t = new Date(r.created_at).toLocaleString('vi-VN', {hour:'2-digit',minute:'2-digit',second:'2-digit',day:'2-digit',month:'2-digit'});
        return `
          <div class="flex items-center justify-between gap-2 py-1 border-b border-slate-200/50 dark:border-slate-800/50 last:border-0">
            <span class="font-semibold" style="color:${p ? p.color : '#10b981'}">${p ? p.icon + ' ' + p.code : r.project_id}</span>
            <span class="text-slate-500 dark:text-slate-400 font-mono">${r.username || 'Ẩn danh'}</span>
            <span class="text-slate-400 font-mono text-[10px]">${t}</span>
          </div>
        `;
      }).join('');
    }
  } catch (e) { console.error(e); }
}

// ---------- AUDIT ----------
async function loadAudit() {
  try {
    const r = await fetch('/api/audit/recent', { credentials: 'include' });
    if (!r.ok) return;
    const d = await r.json();

    const authDiv = document.getElementById('authAudit');
    if (d.auth_audit.length === 0) {
      authDiv.innerHTML = '<div class="text-[11px] text-slate-400 italic">Chưa có bản ghi.</div>';
    } else {
      authDiv.innerHTML = d.auth_audit.map(a => {
        const t = new Date(a.created_at).toLocaleString('vi-VN');
        return `
          <div class="flex items-center gap-2 py-1 border-b border-slate-200/50 dark:border-slate-800/50 last:border-0">
            <span class="${a.success ? 'text-emerald-500' : 'text-rose-500'} font-bold">${a.success ? '✓' : '✕'}</span>
            <span class="font-semibold">${a.username || '—'}</span>
            <span class="text-slate-400 font-mono text-[10px]">${a.reason || ''}</span>
            <span class="ml-auto text-slate-400 font-mono text-[10px]">${t}</span>
          </div>
        `;
      }).join('');
    }

    const accDiv = document.getElementById('projectAccessLog');
    if (d.project_access.length === 0) {
      accDiv.innerHTML = '<div class="text-[11px] text-slate-400 italic">Chưa có bản ghi.</div>';
    } else {
      accDiv.innerHTML = d.project_access.map(a => {
        const p = window.__PROJECTS__.find(x => x.id === a.project_id);
        const t = new Date(a.created_at).toLocaleString('vi-VN');
        return `
          <div class="flex items-center gap-2 py-1 border-b border-slate-200/50 dark:border-slate-800/50 last:border-0">
            <span class="font-semibold" style="color:${p ? p.color : '#10b981'}">${p ? p.code : a.project_id}</span>
            <span class="text-slate-500 dark:text-slate-400">${a.username || 'Ẩn danh'}</span>
            <span class="ml-auto text-slate-400 font-mono text-[10px]">${t}</span>
          </div>
        `;
      }).join('');
    }
  } catch (e) { console.error(e); }
}

// ---------- INIT ----------
window.addEventListener('DOMContentLoaded', async () => {
  await checkAuth();
  loadDashboard();
  refreshHealth(true);
  setInterval(refreshHealth, 45000);  // 45s
  setInterval(loadDashboard, 60000);  // 60s
});
</script>
</body>
</html>
"""

LOGIN_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Đăng nhập · AI/ML Hub</title>
<script src="https://cdn.tailwindcss.com"></script>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@700&display=swap" rel="stylesheet">
<style>
  body { font-family: 'Plus Jakarta Sans', sans-serif; }
  .font-serif { font-family: 'Playfair Display', serif; }
  input { width: 100%; padding: 12px 14px; border-radius: 12px;
    border: 1px solid rgba(100,116,139,0.3); background: rgba(255,255,255,0.85);
    font-size: 14px; transition: border 0.2s; }
  input:focus { outline: none; border-color: #10b981; }
</style>
</head>
<body class="min-h-screen flex items-center justify-center p-4"
      style="background: linear-gradient(135deg, #ecfdf5 0%, #eef2ff 50%, #fef3c7 100%);">

<div class="w-full max-w-md">
  <div class="text-center mb-6">
    <div class="text-4xl mb-2">🌐</div>
    <h1 class="text-2xl font-extrabold font-serif">AI/ML Hub</h1>
    <p class="text-xs text-slate-500 mt-1">Đăng nhập để xem nhật ký & bảng điều khiển nâng cao</p>
  </div>

  <div class="bg-white/80 backdrop-blur-xl rounded-3xl p-7 shadow-2xl border border-white/90 space-y-4">
    <div>
      <h2 class="text-xl font-extrabold font-serif">Đăng nhập</h2>
      <p class="text-xs text-slate-500 mt-1">Dùng tài khoản hub của bạn</p>
    </div>

    <div class="space-y-3">
      <div>
        <label class="text-[11px] font-bold uppercase tracking-wider text-slate-500">Tên đăng nhập</label>
        <input id="username" type="text" placeholder="admin" autocomplete="username" class="mt-1">
      </div>
      <div>
        <label class="text-[11px] font-bold uppercase tracking-wider text-slate-500">Mật khẩu</label>
        <input id="password" type="password" placeholder="••••••••" autocomplete="current-password" class="mt-1">
      </div>
    </div>

    <div id="msg" class="hidden text-xs text-rose-500 font-semibold"></div>

    <button id="btn" onclick="doLogin()"
            class="w-full py-3 rounded-xl text-white text-sm font-bold shadow-lg transition hover:-translate-y-0.5 disabled:opacity-50"
            style="background: linear-gradient(135deg,#10b981,#059669)">
      Đăng nhập
    </button>

    <div class="text-[11px] text-slate-400 text-center">
      Tài khoản mặc định: <code class="px-1.5 py-0.5 rounded bg-slate-100 font-mono">admin / Admin@123</code>
    </div>
  </div>

  <div class="text-center mt-6">
    <a href="/" class="text-xs font-semibold text-emerald-600 hover:underline">← Quay lại trang chủ</a>
  </div>
</div>

<script>
async function doLogin() {
  const btn = document.getElementById('btn');
  const msg = document.getElementById('msg');
  btn.disabled = true; msg.classList.add('hidden');
  try {
    const r = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({
        username: document.getElementById('username').value.trim(),
        password: document.getElementById('password').value,
      }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Đăng nhập thất bại');
    window.location.href = '/';
  } catch (e) {
    msg.textContent = e.message;
    msg.classList.remove('hidden');
  } finally {
    btn.disabled = false;
  }
}
document.addEventListener('keydown', e => { if (e.key === 'Enter') doLogin(); });
</script>
</body>
</html>
"""


# ==============================================================
# ENTRYPOINT
# ==============================================================
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
import asyncio
import hashlib
import json
import os
import secrets
import sqlite3
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# =============================================================================
# 1. CONFIG & DATABASE SETUP
# =============================================================================
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
ARTIFACTS  = BASE_DIR / "artifacts"
DB_PATH    = DATA_DIR / "air_quality.db"

ARTIFACTS.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH    = ARTIFACTS / "model.joblib"
FEATURES_PATH = ARTIFACTS / "feature_columns.json"
METRICS_PATH  = ARTIFACTS / "metrics.json"

TICK_SECONDS  = float(os.getenv("TICK_SECONDS", "3"))
HISTORY_HOURS = int(os.getenv("HISTORY_HOURS", "168"))
BUFFER_MAXLEN = 200

PM25_ALERT_THRESHOLD = float(os.getenv("PM25_ALERT_THRESHOLD", "50"))
PM25_TREND_DELTA = float(os.getenv("PM25_TREND_DELTA", "2"))

TRAIN_END = pd.Timestamp("2015-12-31 23:00:00")
VALID_END = pd.Timestamp("2016-08-31 23:00:00")

MEASUREMENTS = [
    "pm25", "pm10", "so2", "no2", "co", "o3",
    "temperature", "pressure", "dew_point", "rain", "wind_speed",
]

CATEGORICAL = ["station"]
NUMERIC = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "pm25", "pm10", "so2", "no2", "co", "o3",
    "temperature", "pressure", "dew_point", "rain", "wind_speed",
    "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
    "pm25_lag_12", "pm25_lag_24",
    "pm25_roll_mean_3", "pm25_roll_mean_6",
    "pm25_roll_mean_12", "pm25_roll_mean_24",
    "pm25_roll_std_3", "pm25_roll_std_6",
    "pm25_roll_std_12", "pm25_roll_std_24",
]
FEATURE_COLS = CATEGORICAL + NUMERIC
TARGET = "pm25_target"

RENAME_MAP = {
    "PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2",
    "CO": "co", "O3": "o3", "TEMP": "temperature", "PRES": "pressure",
    "DEWP": "dew_point", "RAIN": "rain", "WSPM": "wind_speed",
    "wd": "wind_direction",
}

ACTIVE_SESSIONS = {}

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE,
        password_hash TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS activity_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, action TEXT,
        details TEXT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP)""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT, station TEXT, timestamp TEXT,
        pm25 REAL, pm10 REAL, so2 REAL, no2 REAL, co REAL, o3 REAL,
        temperature REAL, pressure REAL, dew_point REAL, rain REAL, wind_speed REAL,
        UNIQUE(station, timestamp))""")
    cursor.execute("""CREATE TABLE IF NOT EXISTS forecasts (
        id INTEGER PRIMARY KEY AUTOINCREMENT, station TEXT, target_time TEXT,
        forecast_pm25 REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(station, target_time))""")
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                       ("admin", hash_password("admin123")))
    conn.commit()
    conn.close()

init_db()

# =============================================================================
# 2. AUTH
# =============================================================================
class UserAuth(BaseModel):
    username: str
    password: str

class ActivityLogReq(BaseModel):
    action: str
    details: str = ""

def get_current_user(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = authorization.split(" ")[1]
    if token not in ACTIVE_SESSIONS:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return ACTIVE_SESSIONS[token]

def log_activity(username: str, action: str, details: str = ""):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO activity_logs (username, action, details) VALUES (?, ?, ?)",
                 (username, action, details))
    conn.commit()
    conn.close()

# =============================================================================
# 3. DATA LOADING
# =============================================================================
def _generate_demo_data() -> None:
    if any(RAW_DIR.glob("*.csv")) or any(RAW_DIR.glob("*.xlsx")):
        return
    stations = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
                "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan",
                "Wanliu", "Wanshouxigong"]
    hours = 60 * 24
    timestamps = pd.date_range("2013-03-01", periods=hours, freq="h")
    rng = np.random.default_rng(42)
    frames = []
    for i, st in enumerate(stations):
        base = 40 + i * 5
        diurnal = 30 * np.sin(np.arange(hours) / 24 * 2 * np.pi + i * 0.3)
        trend = 15 * np.sin(np.arange(hours) / (24 * 10) * 2 * np.pi)
        pm25 = np.clip(base + diurnal + trend + rng.normal(0, 12, hours), 3, None)
        frames.append(pd.DataFrame({
            "year": timestamps.year, "month": timestamps.month,
            "day": timestamps.day, "hour": timestamps.hour,
            "PM2.5": pm25,
            "PM10": np.clip(pm25 * 1.4 + rng.normal(0, 12, hours), 3, None),
            "SO2": np.clip(rng.normal(20, 12, hours), 2, None),
            "NO2": np.clip(rng.normal(45, 18, hours), 5, None),
            "CO":  np.clip(rng.normal(900, 400, hours), 100, None),
            "O3":  np.clip(rng.normal(70, 25, hours), 5, None),
            "TEMP": 10 + 12 * np.sin(np.arange(hours) / (24 * 30) * 2 * np.pi) + rng.normal(0, 3, hours),
            "PRES": rng.normal(1010, 5, hours),
            "DEWP": rng.normal(-3, 6, hours),
            "RAIN": np.clip(rng.normal(0, 0.6, hours), 0, None),
            "WSPM": np.clip(rng.normal(2.2, 1.0, hours), 0, None),
            "station": st,
        }))
    pd.concat(frames, ignore_index=True).to_csv(RAW_DIR / "demo.csv", index=False)

def load_observations_from_source() -> pd.DataFrame:
    _generate_demo_data()
    frames = [pd.read_csv(p) for p in sorted(RAW_DIR.glob("*.csv"))]
    frames += [pd.read_excel(p) for p in sorted(RAW_DIR.glob("*.xlsx"))]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=RENAME_MAP)
    df = df.dropna(subset=["year", "month", "day", "hour"])
    df["source_datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]].astype(int))
    return df.sort_values(["station", "source_datetime"]).reset_index(drop=True)

def load_observations() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM observations")
    count = cursor.fetchone()[0]
    if count == 0:
        print("[db] Database trống. Import dữ liệu từ file raw...")
        df = load_observations_from_source()
        records = df[["station", "source_datetime"] + MEASUREMENTS].copy()
        records["source_datetime"] = records["source_datetime"].astype(str)
        records.columns = ["station", "timestamp"] + MEASUREMENTS
        records.to_sql("observations", conn, if_exists="append", index=False)
        conn.commit()
    else:
        df = pd.read_sql("SELECT * FROM observations ORDER BY station, timestamp", conn)
        df = df.rename(columns={"timestamp": "source_datetime"})
        df["source_datetime"] = pd.to_datetime(df["source_datetime"])
    conn.close()
    return df

# =============================================================================
# 4. FEATURE ENGINEERING & TRAINING
# =============================================================================
def build_training_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[MEASUREMENTS] = df.groupby("station")[MEASUREMENTS].ffill()
    dt = df["source_datetime"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    grouped = df.groupby("station", group_keys=False)
    for lag in [1, 2, 3, 6, 12, 24]:
        df[f"pm25_lag_{lag}"] = grouped["pm25"].shift(lag)
    df["_past_pm25"] = grouped["pm25"].shift(1)
    for w in [3, 6, 12, 24]:
        df[f"pm25_roll_mean_{w}"] = df.groupby("station")["_past_pm25"].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
        df[f"pm25_roll_std_{w}"] = df.groupby("station")["_past_pm25"].transform(lambda s, w=w: s.rolling(w, min_periods=w).std())
    df = df.drop(columns=["_past_pm25"])
    df[TARGET] = grouped["pm25"].shift(-1)
    return df.dropna(subset=[TARGET, "pm25_lag_24", "pm25_roll_mean_24", "pm25_roll_std_24"]).reset_index(drop=True)

def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("station", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])



def _build_models() -> Dict[str, object]:
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.7,
        n_jobs=-1,
        random_state=42
    )

    extra = ExtraTreesRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42
    )

    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42
    )

    voting = VotingRegressor(
        estimators=[
            ("rf", rf),
            ("extra", extra),
            ("hgb", hgb)
        ],
        weights=[0.4, 0.35, 0.25],
        n_jobs=-1
    )

    stacking = StackingRegressor(
        estimators=[
            ("rf", rf),
            ("extra", extra),
            ("hgb", hgb)
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=TimeSeriesSplit(n_splits=3),
        n_jobs=-1,
        passthrough=False
    )

    return {
        "random_forest": rf,
        "voting": voting,
        "stacking": stacking
    }


    extra = ExtraTreesRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42
    )

    hgb = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42
    )

    voting = VotingRegressor(
        estimators=[
            ("rf", rf),
            ("extra", extra),
            ("hgb", hgb)
        ],
        weights=[0.4, 0.35, 0.25],
        n_jobs=-1
    )

    stacking = StackingRegressor(
        estimators=[
            ("rf", rf),
            ("extra", extra),
            ("hgb", hgb)
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=TimeSeriesSplit(n_splits=3),
        n_jobs=-1,
        passthrough=False
    )

    return {
        "random_forest": rf,
        "voting": voting,
        "stacking": stacking
    }


def _evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(mean_squared_error(y, pred) ** 0.5),
            "r2": float(r2_score(y, pred)), "n": int(len(y))}

def _compute_split(dt: pd.Series):
    if dt.max() >= pd.Timestamp("2016-09-01"):
        return TRAIN_END, VALID_END
    tmin, tmax = dt.min(), dt.max()
    span = tmax - tmin
    return tmin + span * 0.70, tmin + span * 0.85


def run_training_pipeline() -> None:
    print("\n[TRAINING] Starting...", flush=True)

    raw = load_observations()
    data = build_training_features(raw)

    train_end, valid_end = _compute_split(data["source_datetime"])
    dt = data["source_datetime"]

    train = data[dt <= train_end]
    valid = data[(dt > train_end) & (dt <= valid_end)]
    test = data[dt > valid_end]

    pre = _build_preprocessor()
    candidates = _build_models()

    results, fitted = {}, {}

    for name, model in candidates.items():
        print(f"[TRAINING] Training {name}...", flush=True)

        pipe = Pipeline([
            ("preprocessor", pre),
            ("model", model)
        ])

        pipe.fit(train[FEATURE_COLS], train[TARGET])

        results[name] = _evaluate(
            pipe,
            valid[FEATURE_COLS],
            valid[TARGET]
        )

        fitted[name] = pipe

        print(
            f"[TRAINING] Completed {name} - RMSE: {results[name]['rmse']}",
            flush=True
        )

    best_name = min(results, key=lambda k: results[k]["rmse"])

    train_valid = pd.concat([train, valid], ignore_index=True)
    best_pipe = fitted[best_name]

    best_pipe.fit(train_valid[FEATURE_COLS], train_valid[TARGET])

    test_metrics = (
        _evaluate(best_pipe, test[FEATURE_COLS], test[TARGET])
        if len(test) else {}
    )

    display_names = {
        "random_forest": "rf-v1",
        "voting": "rf-voting-v1",
        "stacking": "rf-stacking-v1"
    }

    test_metrics["best_model"] = display_names.get(best_name, best_name)
    test_metrics["val_comparison"] = results

    joblib.dump(best_pipe, MODEL_PATH, compress=3)
    FEATURES_PATH.write_text(json.dumps(FEATURE_COLS, indent=2), "utf-8")
    METRICS_PATH.write_text(json.dumps(test_metrics, indent=2), "utf-8")

    print(f"[TRAINING] ✓ artifacts saved → {ARTIFACTS}", flush=True)


# =============================================================================
# 5. REALTIME
# =============================================================================
@dataclass
class StationBuffer:
    history: Dict[str, deque] = field(default_factory=lambda: {k: deque(maxlen=BUFFER_MAXLEN) for k in MEASUREMENTS})
    timestamps: deque = field(default_factory=lambda: deque(maxlen=BUFFER_MAXLEN))
    def push(self, ts, record):
        for k in MEASUREMENTS: self.history[k].append(record.get(k))
        self.timestamps.append(ts)

class FeatureStore:
    def __init__(self): self.stations: Dict[str, StationBuffer] = {}
    def push(self, station, ts, record): self.stations.setdefault(station, StationBuffer()).push(ts, record)
    def has_history(self, station, minimum=25) -> bool:
        return (station in self.stations and len(self.stations[station].timestamps) >= minimum)
    def build(self, station) -> dict:
        buf, ts = self.stations[station], self.stations[station].timestamps[-1]
        feats = {
            "station": station,
            "hour_sin": float(np.sin(2*np.pi*ts.hour/24)), "hour_cos": float(np.cos(2*np.pi*ts.hour/24)),
            "dow_sin": float(np.sin(2*np.pi*ts.weekday()/7)), "dow_cos": float(np.cos(2*np.pi*ts.weekday()/7)),
            "month_sin": float(np.sin(2*np.pi*(ts.month-1)/12)), "month_cos": float(np.cos(2*np.pi*(ts.month-1)/12)),
        }
        for k in MEASUREMENTS: feats[k] = buf.history[k][-1] if buf.history[k] else np.nan
        pm = list(buf.history["pm25"])
        for lag in [1,2,3,6,12,24]:
            feats[f"pm25_lag_{lag}"] = pm[-(lag+1)] if len(pm) > lag else np.nan
        for w in [3,6,12,24]:
            win = pm[-(w+1):-1]
            if len(win) == w:
                feats[f"pm25_roll_mean_{w}"] = float(np.mean(win))
                feats[f"pm25_roll_std_{w}"] = float(np.std(win, ddof=1))
            else:
                feats[f"pm25_roll_mean_{w}"] = np.nan
                feats[f"pm25_roll_std_{w}"] = np.nan
        return feats

class ModelService:
    def __init__(self):
        self.pipeline, self.feature_columns, self.metrics = None, [], {}
        self.reload()
    def reload(self):
        if MODEL_PATH.exists():
            self.pipeline = joblib.load(MODEL_PATH)
            self.feature_columns = json.loads(FEATURES_PATH.read_text("utf-8"))
            self.metrics = json.loads(METRICS_PATH.read_text("utf-8"))
    @property
    def ready(self) -> bool: return self.pipeline is not None
    def predict(self, feature_row: dict) -> float:
        if not self.ready: return float("nan")
        row = {c: feature_row.get(c, np.nan) for c in self.feature_columns}
        return max(float(self.pipeline.predict(pd.DataFrame([row]))[0]), 0.0)

def _isnan(v):
    try: return v is None or np.isnan(float(v))
    except Exception: return True

def _safe(v):
    if v is None: return None
    try:
        if np.isnan(v): return None
    except Exception: pass
    return round(float(v), 2)

def aqi_level(pm25) -> str:
    if pm25 is None or _isnan(pm25): return "unknown"
    v = float(pm25)
    if v <= 25: return "good"
    if v <= 50: return "moderate"
    if v <= 80: return "unhealthy"
    return "very_unhealthy"

class RealtimeConsumer:
    def __init__(self, model_service: ModelService):
        self.model, self.store = model_service, FeatureStore()
        self.df, self.timestamps, self.cursor = None, [], 0
        self.latest_obs, self.latest_forecast = {}, {}
        self.error_history, self.rolling_mae = defaultdict(lambda: deque(maxlen=24)), {}
        self._task, self._subs, self._lock = None, [], asyncio.Lock()
        self.sequence, self.db_count = 0, 0
        self.fc_vs_actual = defaultdict(lambda: deque(maxlen=60))
        self._day_night = {"day": 0.0, "night": 0.0}
        self.trends: Dict[str, dict] = {}
        self.data_completeness: Dict[str, float] = {}

    async def start(self):
        self.df = load_observations()
        self.timestamps = sorted(self.df["source_datetime"].unique())
        conn = sqlite3.connect(DB_PATH)
        self.db_count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        conn.close()
        warm_idx = max(len(self.timestamps) - HISTORY_HOURS - 1, 0)
        self.cursor = warm_idx
        warm = self.df[self.df["source_datetime"] <= self.timestamps[warm_idx]]
        for _, row in warm.iterrows():
            self.store.push(row["station"], row["source_datetime"], {k: row.get(k) for k in MEASUREMENTS})
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try: await self._task
            except asyncio.CancelledError: pass

    async def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=8)
        self._subs.append(q)
        return q

    def unsubscribe(self, q):
        if q in self._subs: self._subs.remove(q)

    def snapshot(self) -> dict:
        self.sequence += 1
        items = []
        for st, obs in self.latest_obs.items():
            v = obs.get("pm25")
            if v is not None and not _isnan(v):
                items.append({"station": st, "pm25": round(float(v), 2)})
        items.sort(key=lambda x: x["pm25"])
        rankings = {"best": items[:3], "worst": list(reversed(items[-3:])) if items else []}

        station_status = []
        for st, obs in self.latest_obs.items():
            pm = obs.get("pm25")
            fc = self.latest_forecast.get(st)
            tr = self.trends.get(st, {"direction": "stable", "change": 0})
            station_status.append({
                "station": st,
                "pm25": _safe(pm),
                "forecast": fc,
                "aqi_level": aqi_level(pm),
                "trend": tr.get("direction", "stable"),
                "trend_change": tr.get("change", 0),
                "rolling_mae": self.rolling_mae.get(st),
                "data_pct": self.data_completeness.get(st, 0),
            })
        station_status.sort(key=lambda x: (x["pm25"] is None, x["pm25"] or 0))

        return {
            "type": "snapshot", "sequence": self.sequence, "db_count": self.db_count,
            "current_time": str(self.timestamps[self.cursor]) if self.timestamps else None,
            "stations": self._payload(), "metrics": self.model.metrics,
            "rankings": rankings, "station_status": station_status,
            "day_night": self._day_night,
            "fc_vs_actual": {st: list(v) for st, v in self.fc_vs_actual.items()},
            "alert_threshold": PM25_ALERT_THRESHOLD,
        }

    def _payload(self) -> dict:
        return {st: {"observation": {"time": str(obs["time"]), **{k: _safe(obs.get(k)) for k in MEASUREMENTS}},
                     "forecast": self.latest_forecast.get(st),
                     "rolling_mae": self.rolling_mae.get(st),
                     "trend": self.trends.get(st, {})}
                for st, obs in self.latest_obs.items()}

    async def _loop(self):
        while True:
            try:
                async with self._lock: self._tick()
                await self._broadcast()
            except Exception as e: print("[consumer] error:", e)
            await asyncio.sleep(TICK_SECONDS)

    def _tick(self):
        if self.cursor + 1 >= len(self.timestamps):
            self.cursor = max(len(self.timestamps) - HISTORY_HOURS - 1, 0)
        self.cursor += 1
        now = self.timestamps[self.cursor]
        batch = self.df[self.df["source_datetime"] == now]
        conn = sqlite3.connect(DB_PATH)
        for _, row in batch.iterrows():
            station, record, time_str = row["station"], {k: row.get(k) for k in MEASUREMENTS}, str(now)
            conn.execute("""INSERT OR IGNORE INTO observations
                (station, timestamp, pm25, pm10, so2, no2, co, o3, temperature, pressure, dew_point, rain, wind_speed)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (station, time_str, *[record.get(k) for k in MEASUREMENTS]))
            prev_fc = self.latest_forecast.get(station)
            if prev_fc is not None and not _isnan(record.get("pm25")):
                self.error_history[station].append(round(float(abs(record["pm25"] - prev_fc)), 2))
                self.rolling_mae[station] = round(float(np.mean(self.error_history[station])), 2)
                self.fc_vs_actual[station].append({
                    "time": str(now), "actual": round(float(record["pm25"]), 2),
                    "forecast": round(float(prev_fc), 2)})
            self.store.push(station, now, record)
            self.latest_obs[station] = {"time": now, **record}
            if self.store.has_history(station, 25) and self.model.ready:
                pred = self.model.predict(self.store.build(station))
                if not _isnan(pred):
                    self.latest_forecast[station] = round(pred, 2)
                    conn.execute("INSERT OR IGNORE INTO forecasts (station, target_time, forecast_pm25) VALUES (?,?,?)",
                                 (station, time_str, round(pred, 2)))
        conn.commit()
        conn.close()
        self.db_count += len(batch)
        self._update_insights()
        try:
            recent = self.df[(self.df["source_datetime"] <= now) &
                             (self.df["source_datetime"] > now - pd.Timedelta(days=7))]
            if not recent.empty:
                hrs = recent["source_datetime"].dt.hour
                day_mask = (hrs >= 6) & (hrs < 18)
                self._day_night = {
                    "day": round(float(recent.loc[day_mask, "pm25"].mean()), 2),
                    "night": round(float(recent.loc[~day_mask, "pm25"].mean()), 2)}
        except Exception as e:
            print("[day/night] error:", e)

    def _update_insights(self):
        for station, buf in self.store.stations.items():
            vals = list(buf.history["pm25"])
            valid = [v for v in vals[-12:] if v is not None and not _isnan(v)]
            if len(valid) >= 12:
                recent_avg = float(np.mean(valid[-6:]))
                older_avg = float(np.mean(valid[:6]))
                diff = recent_avg - older_avg
                direction = "rising" if diff > PM25_TREND_DELTA else "falling" if diff < -PM25_TREND_DELTA else "stable"
                self.trends[station] = {"direction": direction, "change": round(diff, 1),
                                        "recent": round(recent_avg, 1), "older": round(older_avg, 1)}
            else:
                self.trends[station] = {"direction": "stable", "change": 0}
            recent_24 = vals[-24:]
            valid_24 = sum(1 for v in recent_24 if v is not None and not _isnan(v))
            self.data_completeness[station] = round(valid_24 / 24 * 100, 1) if recent_24 else 0.0

    async def _broadcast(self):
        payload = {"type": "update", **self.snapshot()}
        for q in list(self._subs):
            try: q.put_nowait(payload)
            except asyncio.QueueFull: pass

# =============================================================================
# 6. FASTAPI
# =============================================================================
model_service = ModelService()
consumer = RealtimeConsumer(model_service)

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not model_service.ready:
        run_training_pipeline()
        model_service.reload()
    await consumer.start()
    yield
    await consumer.stop()

app = FastAPI(title="Air Quality Forecast Platform", lifespan=lifespan)

@app.post("/api/v1/auth/register")
def register(user: UserAuth):
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                     (user.username, hash_password(user.password)))
        conn.commit()
        log_activity(user.username, "REGISTER", "Tạo tài khoản mới")
        return {"status": "success", "message": "Đăng ký thành công"}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Tên đăng nhập đã tồn tại")
    finally:
        conn.close()

@app.post("/api/v1/auth/login")
def login(user: UserAuth):
    conn = sqlite3.connect(DB_PATH)
    res = conn.execute("SELECT password_hash FROM users WHERE username = ?", (user.username,)).fetchone()
    conn.close()
    if not res or res[0] != hash_password(user.password):
        raise HTTPException(status_code=401, detail="Sai tài khoản hoặc mật khẩu")
    token = secrets.token_hex(16)
    ACTIVE_SESSIONS[token] = user.username
    log_activity(user.username, "LOGIN", "Đăng nhập hệ thống")
    return {"status": "success", "token": token, "username": user.username}

@app.post("/api/v1/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ")[1]
        username = ACTIVE_SESSIONS.pop(token, None)
        if username: log_activity(username, "LOGOUT", "Đăng xuất")
    return {"status": "success"}

@app.post("/api/v1/activity/log")
def log_user_action(req: ActivityLogReq, current_user: str = Depends(get_current_user)):
    log_activity(current_user, req.action, req.details)
    return {"status": "success"}

@app.get("/api/v1/activity/recent")
def recent_activities(current_user: str = Depends(get_current_user)):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT action, details, timestamp FROM activity_logs WHERE username=? ORDER BY id DESC LIMIT 10",
                        (current_user,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.get("/", response_class=HTMLResponse)
def index(): return DASHBOARD_HTML

@app.get("/api/v1/health")
def health(): return {"status": "ok", "model_ready": model_service.ready}

@app.get("/api/v1/metrics")
def metrics(current_user: str = Depends(get_current_user)): return model_service.metrics

@app.websocket("/ws/v1/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    token = ws.query_params.get("token")
    if token not in ACTIVE_SESSIONS:
        await ws.close(code=1008)
        return
    q = await consumer.subscribe()
    try:
        await ws.send_json(consumer.snapshot())
        while True:
            await ws.send_json(await q.get())
    except WebSocketDisconnect:
        pass
    finally:
        consumer.unsubscribe(q)

# =============================================================================
# 7. DASHBOARD HTML — Tab Navigation + Dark Mode + 5 Features
# =============================================================================
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Air Quality Forecast Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root {
  --bg-sky: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 100%);
  --panel: rgba(255, 255, 255, 0.9);
  --text: #0f172a;
  --text-muted: #64748b;
  --primary: #0ea5e9;
  --primary-hover: #0284c7;
  --accent: #f59e0b;
  --border: #bae6fd;
  --shadow: 0 8px 32px rgba(14, 165, 233, 0.1);
  --glass-border: 1px solid rgba(255, 255, 255, 0.6);
  --input-bg: #ffffff;
  --row-alt: rgba(14, 165, 233, 0.04);
  --tabbar-bg: rgba(255, 255, 255, 0.95);
}
body.dark {
  --bg-sky: linear-gradient(135deg, #0b1220 0%, #111827 60%, #1e293b 100%);
  --panel: rgba(30, 41, 59, 0.88);
  --text: #f1f5f9;
  --text-muted: #94a3b8;
  --border: #334155;
  --shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
  --glass-border: 1px solid rgba(255, 255, 255, 0.08);
  --input-bg: rgba(15, 23, 42, 0.9);
  --row-alt: rgba(255, 255, 255, 0.03);
  --tabbar-bg: rgba(15, 23, 42, 0.95);
}
* { box-sizing: border-box; font-family: "Segoe UI", system-ui, sans-serif; }
body { margin: 0; background: var(--bg-sky); color: var(--text); min-height: 100vh;
  transition: background 0.3s, color 0.3s; }

/* ===== AUTH ===== */
#auth-screen { display: flex; justify-content: center; align-items: center; height: 100vh;
  background: url('https://www.transparenttextures.com/patterns/clouds.png'), var(--bg-sky); }
.auth-box { background: var(--panel); padding: 40px; border-radius: 16px; width: 100%; max-width: 400px;
  box-shadow: var(--shadow); border: var(--glass-border); backdrop-filter: blur(10px); }
.auth-box h2 { text-align: center; color: var(--primary); margin-bottom: 24px; letter-spacing: 1px; }
.auth-box input { width: 100%; padding: 12px; margin-bottom: 16px; border: 1px solid var(--border);
  border-radius: 8px; font-size: 15px; outline: none; background: var(--input-bg); color: var(--text); transition: 0.3s; }
.auth-box input:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(14,165,233,0.2); }
.auth-box button { width: 100%; padding: 12px; background: var(--primary); color: white;
  border: none; border-radius: 8px; font-size: 16px; font-weight: 600; cursor: pointer; transition: 0.2s; }
.auth-box button:hover { background: var(--primary-hover); transform: translateY(-1px); }
.auth-toggle { text-align: center; margin-top: 16px; font-size: 14px; color: var(--text-muted); }
.auth-toggle a { color: var(--primary); cursor: pointer; text-decoration: underline; font-weight: 600; }

/* ===== HEADER ===== */
#app-screen { display: none; }
header { background: var(--panel); color: var(--text); padding: 14px 28px;
  display: flex; justify-content: space-between; align-items: center;
  border-bottom: 1px solid var(--border); backdrop-filter: blur(10px);
  box-shadow: 0 2px 10px rgba(0,0,0,0.04); position: sticky; top: 0; z-index: 50; }
header h1 { margin: 0; font-size: 20px; font-weight: 700; color: var(--primary);
  display: flex; align-items: center; gap: 10px; }
.header-right { display: flex; align-items: center; gap: 14px; }
.user-info { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 8px; color: var(--text-muted); }
.logout-btn { background: transparent; color: var(--primary); border: 1px solid var(--primary);
  padding: 6px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; transition: 0.2s; }
.logout-btn:hover { background: var(--primary); color: white; }
.theme-toggle { padding: 0; width: 36px; height: 36px; border-radius: 50%; font-size: 16px;
  display: flex; align-items: center; justify-content: center;
  background: transparent; color: var(--text); border: 1px solid var(--border);
  cursor: pointer; transition: 0.2s; }
.theme-toggle:hover { background: rgba(14,165,233,0.15); color: var(--primary); transform: scale(1.08); }

/* ===== TAB BAR (giống ảnh) ===== */
.tab-bar { display: flex; gap: 4px; padding: 10px 24px; background: var(--tabbar-bg);
  border-bottom: 1px solid var(--border); overflow-x: auto;
  position: sticky; top: 64px; z-index: 45; backdrop-filter: blur(10px);
  box-shadow: 0 2px 8px rgba(0,0,0,0.03); }
.tab-bar::-webkit-scrollbar { height: 4px; }
.tab-bar::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
.tab-btn {
  padding: 9px 16px; border: none; background: transparent; color: var(--text-muted);
  font-size: 13.5px; font-weight: 700; cursor: pointer; border-radius: 22px;
  white-space: nowrap; transition: all 0.2s; display: flex; align-items: center; gap: 6px;
  font-family: inherit;
}
.tab-btn:hover { background: rgba(14, 165, 233, 0.08); color: var(--primary); }
.tab-btn.active {
  background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
  color: white; box-shadow: 0 4px 14px rgba(14, 165, 233, 0.4);
}

/* ===== PERSISTENT BAR (session + toolbar) ===== */
.persistent { padding: 16px 28px; max-width: 1300px; margin: 0 auto; }
.top-bar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
.top-item { background: var(--panel); padding: 12px 16px; border-radius: 10px;
  border: var(--glass-border); box-shadow: var(--shadow); backdrop-filter: blur(10px); }
.top-item label { display: block; font-size: 11px; color: var(--text-muted); margin-bottom: 4px;
  text-transform: uppercase; letter-spacing: 0.5px; font-weight: 700; }
.top-item div { font-size: 15px; font-weight: 700; color: var(--primary); }
.toolbar { display: flex; align-items: center; gap: 14px;
  background: var(--panel); padding: 12px 18px; border-radius: 12px;
  border: var(--glass-border); box-shadow: var(--shadow); flex-wrap: wrap; }
.toolbar label { font-size: 13px; font-weight: 700; color: var(--text); }
.toolbar select { padding: 9px 12px; border: 1px solid var(--border); border-radius: 8px;
  font-size: 13px; outline: none; min-width: 200px; background: var(--input-bg);
  color: var(--text); font-weight: 500; }
.toolbar button { padding: 9px 16px; background: var(--primary); color: white;
  border: none; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; transition: 0.2s; }
.toolbar button:hover { background: var(--primary-hover); }
.toolbar .time { font-size: 13px; color: var(--text-muted); font-weight: 500; }
.threshold-box { display: flex; align-items: center; gap: 8px; }
.threshold-box input { width: 72px; padding: 8px 10px; border: 1px solid var(--border);
  border-radius: 8px; font-size: 13px; font-weight: 700; background: var(--input-bg);
  color: var(--primary); text-align: center; outline: none; }
.threshold-box input:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(14,165,233,0.15); }

/* ===== TAB CONTENT ===== */
main { padding: 24px 28px 80px; max-width: 1300px; margin: 0 auto; }
.tab-content { display: none; animation: fadeIn 0.25s ease; }
.tab-content.active { display: block; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

.tab-intro { background: var(--panel); padding: 14px 18px; border-radius: 10px;
  border-left: 4px solid var(--primary); margin-bottom: 18px; font-size: 13px;
  color: var(--text-muted); line-height: 1.6; backdrop-filter: blur(10px);
  box-shadow: var(--shadow); }
.tab-intro strong { color: var(--primary); }

/* ===== CARDS & GRIDS ===== */
.kpi-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 18px; }
.kpi { background: var(--panel); padding: 22px; border-radius: 12px;
  border: var(--glass-border); box-shadow: var(--shadow); backdrop-filter: blur(10px); }
.kpi .label { font-size: 13px; color: var(--text-muted); margin-bottom: 10px; font-weight: 600; }
.kpi .value { font-size: 34px; font-weight: 800; color: var(--text); }
.kpi .unit { font-size: 14px; color: var(--text-muted); font-weight: 500; }
.kpi.forecast .value { color: var(--accent); }
.kpi-main { display: flex; align-items: center; gap: 12px; }
.aqi-dot { width: 24px; height: 24px; border-radius: 50%; background: #94a3b8;
  box-shadow: 0 0 0 4px rgba(148,163,184,0.2); flex-shrink: 0; transition: all 0.4s; }
.aqi-label { margin-top: 10px; font-size: 13px; font-weight: 700; color: var(--text-muted); }
.health-advice { margin-top: 12px; padding: 10px 14px; border-radius: 8px;
  background: rgba(14,165,233,0.08); border-left: 3px solid var(--primary);
  font-size: 13px; line-height: 1.5; color: var(--text); min-height: 40px; }

.trend-box { margin-top: 12px; padding: 10px 14px; border-radius: 8px;
  background: rgba(100,116,139,0.08); font-size: 13px; display: flex; align-items: center;
  gap: 8px; font-weight: 600; }
.trend-box.rising { background: rgba(239,68,68,0.1); color: #dc2626; }
.trend-box.falling { background: rgba(34,197,94,0.1); color: #16a34a; }
.trend-box.stable { background: rgba(100,116,139,0.1); color: #64748b; }
.trend-arrow { font-size: 20px; font-weight: 900; }

.insight-grid-2 { display: grid; grid-template-columns: 1fr 1.2fr; gap: 16px; margin-bottom: 18px; }
.insight-grid-3 { display: grid; grid-template-columns: 1fr 1fr 1.3fr; gap: 16px; margin-bottom: 18px; }
.insight-card { background: var(--panel); padding: 20px; border-radius: 12px;
  border: var(--glass-border); box-shadow: var(--shadow); backdrop-filter: blur(10px); }
.insight-card h3 { margin: 0 0 16px; font-size: 15px; color: var(--primary);
  display: flex; align-items: center; gap: 8px; }

/* ===== RANKING ===== */
.rank-section { margin-bottom: 14px; }
.rank-section:last-child { margin-bottom: 0; }
.rank-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px;
  color: var(--text-muted); font-weight: 700; margin-bottom: 8px; }
.rank-item { display: flex; align-items: center; gap: 10px; padding: 8px 12px;
  border-radius: 6px; background: var(--row-alt); margin-bottom: 6px; font-size: 14px; }
.rank-pos { width: 22px; height: 22px; border-radius: 50%; background: var(--primary);
  color: white; font-size: 11px; font-weight: 700; display: flex;
  align-items: center; justify-content: center; }
.rank-item.best .rank-pos { background: #22c55e; }
.rank-item.worst .rank-pos { background: #ef4444; }
.rank-name { flex: 1; font-weight: 600; color: var(--text); }
.rank-value { font-weight: 700; font-size: 14px; }
.rank-dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }

/* ===== TABLES ===== */
.station-table, .perf-table, .trend-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.station-table th, .perf-table th, .trend-table th { text-align: left; padding: 8px 10px;
  font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
  color: var(--text-muted); border-bottom: 1px solid var(--border); font-weight: 700; }
.station-table td, .perf-table td, .trend-table td { padding: 8px 10px;
  border-bottom: 1px solid var(--border); color: var(--text); }
.station-table tbody tr:nth-child(even),
.perf-table tbody tr:nth-child(even),
.trend-table tbody tr:nth-child(even) { background: var(--row-alt); }
.station-table tbody tr:hover,
.trend-table tbody tr:hover { background: rgba(14,165,233,0.08); cursor: pointer; }
.st-name { font-weight: 700; }
.st-trend-r { color: #dc2626; font-weight: 700; }
.st-trend-f { color: #16a34a; font-weight: 700; }
.st-trend-s { color: #64748b; font-weight: 700; }
.data-bar-bg { width: 60px; height: 6px; background: var(--border); border-radius: 3px;
  overflow: hidden; display: inline-block; vertical-align: middle; }
.data-bar-fill { height: 100%; background: linear-gradient(90deg, #22c55e, #16a34a);
  border-radius: 3px; transition: width 0.4s; }
.data-bar-fill.mid { background: linear-gradient(90deg, #f59e0b, #d97706); }
.data-bar-fill.low { background: linear-gradient(90deg, #ef4444, #dc2626); }

.badge-good { background: rgba(34,197,94,0.15); color: #16a34a;
  padding: 2px 10px; border-radius: 12px; font-size: 11px; font-weight: 700; }
.badge-fair { background: rgba(245,158,11,0.15); color: #d97706;
  padding: 2px 10px; border-radius: 12px; font-size: 11px; font-weight: 700; }
.badge-poor { background: rgba(239,68,68,0.15); color: #dc2626;
  padding: 2px 10px; border-radius: 12px; font-size: 11px; font-weight: 700; }

/* ===== DAY/NIGHT ===== */
.dn-bars { display: flex; justify-content: space-around; align-items: flex-end;
  gap: 16px; padding-top: 10px; height: 200px; }
.dn-bar-group { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 8px; }
.dn-bar-wrap { flex: 1; width: 64px; display: flex; align-items: flex-end;
  background: var(--row-alt); border-radius: 8px; overflow: hidden; min-height: 130px; }
.dn-bar { width: 100%; border-radius: 8px 8px 0 0; transition: height 0.6s ease; min-height: 4px; }
.dn-bar.day { background: linear-gradient(180deg, #fbbf24 0%, #f59e0b 100%); }
.dn-bar.night { background: linear-gradient(180deg, #818cf8 0%, #4f46e5 100%); }
.dn-label { font-size: 12px; font-weight: 600; color: var(--text); text-align: center; }
.dn-value { font-size: 15px; font-weight: 800; color: var(--primary); }
.dn-unit { font-size: 11px; color: var(--text-muted); font-weight: 500; }

/* ===== COMPLETENESS ===== */
.comp-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }
.comp-name { width: 100px; font-weight: 600; color: var(--text); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.comp-bar-bg { flex: 1; height: 8px; background: var(--border); border-radius: 4px; overflow: hidden; }
.comp-bar-fill { height: 100%; border-radius: 4px; transition: width 0.4s; }
.comp-pct { width: 44px; text-align: right; font-weight: 700; color: var(--text); font-size: 11px; }

/* ===== ALERT BANNER ===== */
.alert-banner { background: linear-gradient(90deg, #fef3c7 0%, #fed7aa 100%);
  border-bottom: 2px solid #f59e0b; padding: 12px 24px;
  display: flex; align-items: center; gap: 12px; font-weight: 600; color: #92400e;
  position: sticky; top: 56px; z-index: 46; }
.alert-banner.danger { background: linear-gradient(90deg, #fee2e2 0%, #fecaca 100%);
  border-bottom-color: #ef4444; color: #991b1b; }
.alert-banner button { margin-left: auto; background: transparent; border: none;
  cursor: pointer; font-size: 16px; color: inherit; }

/* ===== BIG ALERT CARD (tab 2) ===== */
.big-alert-card { padding: 24px; border-radius: 12px; margin-bottom: 16px;
  border-left: 6px solid #94a3b8; background: var(--panel); box-shadow: var(--shadow); }
.big-alert-card.good { border-left-color: #22c55e; }
.big-alert-card.moderate { border-left-color: #f59e0b; }
.big-alert-card.unhealthy { border-left-color: #ef4444; }
.big-alert-card.very_unhealthy { border-left-color: #a855f7; }
.big-alert-head { display: flex; align-items: center; gap: 14px; margin-bottom: 14px; }
.big-alert-icon { font-size: 36px; }
.big-alert-title { font-size: 20px; font-weight: 800; }
.big-alert-subtitle { font-size: 13px; color: var(--text-muted); margin-top: 2px; }
.big-alert-body { font-size: 14px; line-height: 1.7; color: var(--text); }
.big-alert-body strong { color: var(--text); }

/* ===== CHARTS ===== */
.chart-container { background: var(--panel); padding: 22px; border-radius: 12px;
  border: var(--glass-border); box-shadow: var(--shadow); backdrop-filter: blur(10px); }
.chart-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
.chart-header h2 { margin: 0; font-size: 16px; color: var(--text); }
.legend { display: flex; gap: 18px; font-size: 13px; color: var(--text-muted); font-weight: 500; }
.legend-item { display: flex; align-items: center; gap: 8px; }
.box-blue { width: 20px; height: 4px; background: var(--primary); border-radius: 2px; }
.box-orange { width: 20px; height: 4px; background: var(--accent); border-radius: 2px; }

/* ===== ACTIVITY PANEL ===== */
#activity-panel { position: fixed; bottom: 24px; right: 24px; width: 320px;
  background: var(--panel); border: var(--glass-border); border-radius: 12px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.15); font-size: 13px;
  backdrop-filter: blur(10px); overflow: hidden; z-index: 100; }
.activity-header { background: var(--row-alt); padding: 14px 20px;
  border-bottom: 1px solid var(--border); font-weight: 700;
  display: flex; justify-content: space-between; color: var(--primary); }
.activity-body { padding: 16px 20px; max-height: 250px; overflow-y: auto; }
.activity-item { margin-bottom: 12px; padding-bottom: 12px; border-bottom: 1px dashed var(--border); }
.activity-item:last-child { border-bottom: none; margin-bottom: 0; padding-bottom: 0; }
.activity-item .act-name { font-weight: 700; color: var(--primary); font-size: 13px; }
.activity-item .act-time { font-size: 11px; color: var(--text-muted); margin-top: 4px; }

/* ===== RESPONSIVE ===== */
@media (max-width: 1100px) {
  .insight-grid-3 { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 900px) {
  .insight-grid-2, .insight-grid-3 { grid-template-columns: 1fr; }
  .top-bar { grid-template-columns: 1fr 1fr; }
  .kpi-grid { grid-template-columns: 1fr; }
  .tab-bar { top: 56px; }
}
</style>
</head>
<body>

<!-- AUTH -->
<div id="auth-screen">
  <div class="auth-box">
    <h2 id="auth-title">Đăng Nhập</h2>
    <input type="text" id="username" placeholder="Tên đăng nhập (admin)" />
    <input type="password" id="password" placeholder="Mật khẩu (admin123)" />
    <input type="password" id="confirm-password" placeholder="Nhập lại mật khẩu" style="display: none;" />
    <button onclick="handleAuth()" id="auth-btn">Đăng Nhập</button>
    <div class="auth-toggle">
      <span id="toggle-text">Chưa có tài khoản?</span>
      <a onclick="toggleAuthMode()">Đăng ký ngay</a>
    </div>
  </div>
</div>

<!-- APP -->
<div id="app-screen">
  <div id="alert-banner" class="alert-banner" style="display:none;">
    <span>⚠️</span>
    <span id="alert-text"></span>
    <button onclick="dismissAlert()" title="Đóng">✖</button>
  </div>

  <header>
    <h1>☁️ Air Quality Forecast</h1>
    <div class="header-right">
      <div id="status-badge" style="background-color: #dcfce7; color: #166534; padding: 6px 14px; border-radius: 20px; font-size: 12px; font-weight: 700; display: flex; align-items: center; gap: 6px;">
        <span style="width:8px; height:8px; background:#22c55e; border-radius:50%;"></span> Realtime
      </div>
      <button class="theme-toggle" id="theme-toggle" onclick="toggleTheme()" title="Chuyển giao diện">🌙</button>
      <div class="user-info">👤 <span id="current-user">-</span></div>
      <button class="logout-btn" onclick="handleLogout()">Đăng xuất</button>
    </div>
  </header>

  <!-- TAB BAR (giống ảnh) -->
  <nav class="tab-bar" id="tab-bar">
    <button class="tab-btn active" data-tab="tab1">🌫️ Chất lượng &amp; Sức khỏe</button>
    <button class="tab-btn" data-tab="tab2">⚠️ Cảnh báo &amp; Xu hướng</button>
    <button class="tab-btn" data-tab="tab3">🏭 12 Trạm quan trắc</button>
    <button class="tab-btn" data-tab="tab4">📊 Đánh giá mô hình</button>
    <button class="tab-btn" data-tab="tab5">🔬 Phân tích dữ liệu</button>
  </nav>

  <!-- PERSISTENT: session info + toolbar -->
  <div class="persistent">
    <section class="top-bar">
      <div class="top-item"><label>Shared session</label><div id="session-token">-</div></div>
      <div class="top-item"><label>Sequence</label><div id="sequence">0</div></div>
      <div class="top-item"><label>Trạm sẵn sàng</label><div id="station-count">0/12</div></div>
      <div class="top-item"><label>Model</label><div id="model-name">-</div></div>
    </section>
    <section class="toolbar">
      <label for="station-select">Trạm quan trắc</label>
      <select id="station-select"></select>
      <button onclick="logAction('REFRESH', 'Làm mới dữ liệu')">Làm mới</button>
      <div style="display:flex; align-items:center; gap:14px; margin-left:auto; flex-wrap:wrap;">
        <div class="threshold-box">
          <label style="font-size:12px;">Ngưỡng cảnh báo</label>
          <input type="number" id="threshold-input" value="50" min="10" max="200" step="5" />
          <span style="font-size:11px; color:var(--text-muted);">µg/m³</span>
        </div>
        <span class="time" id="update-time">Cập nhật --:--:--</span>
      </div>
    </section>
  </div>

  <!-- ===================================================================
       TAB 1: CHẤT LƯỢNG & SỨC KHỎE
       =================================================================== -->
  <main>
    <div class="tab-content active" id="tab1">
      <div class="tab-intro">
        <strong>① Đánh giá chất lượng không khí và sức khỏe</strong> — Đèn giao thông AQI và lời khuyên sức khỏe cho trạm đang chọn.
      </div>
      <section class="kpi-grid">
        <div class="kpi">
          <div class="label">PM2.5 quan trắc — Đèn giao thông</div>
          <div class="kpi-main">
            <span class="aqi-dot" id="aqi-dot"></span>
            <span class="value"><span id="obs-value">-</span> <span class="unit">µg/m³</span></span>
          </div>
          <div class="aqi-label" id="aqi-label">—</div>
          <div class="health-advice" id="health-advice">💡 Đang chờ dữ liệu…</div>
        </div>
        <div class="kpi forecast">
          <div class="label">PM2.5 dự báo (+1h)</div>
          <div class="value"><span id="fc-value">-</span> <span class="unit">µg/m³</span></div>
          <div class="trend-box stable" id="trend-box">
            <span class="trend-arrow" id="trend-arrow">→</span>
            <span id="trend-text">Xu hướng: ổn định</span>
          </div>
        </div>
        <div class="kpi">
          <div class="label">Forecast horizon</div>
          <div class="value">1 <span class="unit">giờ</span></div>
          <div class="aqi-label">Rolling MAE: <span id="mae-value">—</span></div>
        </div>
      </section>
      <section class="chart-container">
        <div class="chart-header">
          <h2>Quan trắc và dự báo gần đây</h2>
          <div class="legend">
            <div class="legend-item"><div class="box-blue"></div> Quan trắc</div>
            <div class="legend-item"><div class="box-orange"></div> Dự báo + 1h</div>
          </div>
        </div>
        <canvas id="chart" height="80"></canvas>
      </section>
    </div>

    <!-- ===================================================================
         TAB 2: CẢNH BÁO & XU HƯỚNG
         =================================================================== -->
    <div class="tab-content" id="tab2">
      <div class="tab-intro">
        <strong>② Cảnh báo và theo dõi xu hướng ô nhiễm</strong> — Cảnh báo vượt ngưỡng và xu hướng PM2.5 tăng/giảm.
      </div>
      <div class="big-alert-card good" id="big-alert-card">
        <div class="big-alert-head">
          <span class="big-alert-icon" id="big-alert-icon">✅</span>
          <div>
            <div class="big-alert-title" id="big-alert-title">Không khí trong lành</div>
            <div class="big-alert-subtitle" id="big-alert-subtitle">PM2.5 dưới ngưỡng cảnh báo</div>
          </div>
        </div>
        <div class="big-alert-body" id="big-alert-body">Đang tải…</div>
      </div>

      <section class="insight-grid-2">
        <div class="insight-card">
          <h3>📈 Xu hướng theo trạm (so với 6h trước)</h3>
          <div style="max-height: 380px; overflow-y: auto;">
            <table class="trend-table">
              <thead>
                <tr>
                  <th>Trạm</th>
                  <th>PM2.5</th>
                  <th>Xu hướng</th>
                  <th>Δ</th>
                </tr>
              </thead>
              <tbody id="trend-table-body">
                <tr><td colspan="4" style="text-align:center; color:var(--text-muted);">Đang tải…</td></tr>
              </tbody>
            </table>
          </div>
        </div>
        <div class="insight-card">
          <h3>🚨 Các trạm đang có xu hướng TĂNG</h3>
          <div id="rising-list">
            <div style="color:var(--text-muted); font-size:13px;">Đang tải…</div>
          </div>
        </div>
      </section>
    </div>

    <!-- ===================================================================
         TAB 3: 12 TRẠM QUAN TRẮC
         =================================================================== -->
    <div class="tab-content" id="tab3">
      <div class="tab-intro">
        <strong>③ Giám sát và so sánh 12 trạm quan trắc</strong> — Xếp hạng trạm sạch/ô nhiễm và bảng trạng thái hoạt động.
      </div>
      <section class="insight-grid-2">
        <div class="insight-card">
          <h3>🏆 Xếp hạng chất lượng không khí</h3>
          <div class="rank-section">
            <div class="rank-title">🟢 Sạch nhất (PM2.5 thấp nhất)</div>
            <div id="rank-best"></div>
          </div>
          <div class="rank-section">
            <div class="rank-title">🔴 Ô nhiễm nhất (PM2.5 cao nhất)</div>
            <div id="rank-worst"></div>
          </div>
        </div>
        <div class="insight-card">
          <h3>📋 Bảng trạng thái 12 trạm</h3>
          <div style="max-height: 420px; overflow-y: auto;">
            <table class="station-table">
              <thead>
                <tr>
                  <th>Trạm</th>
                  <th>PM2.5</th>
                  <th>Dự báo</th>
                  <th>AQI</th>
                  <th>Xu hướng</th>
                  <th>Dữ liệu</th>
                </tr>
              </thead>
              <tbody id="station-status-body">
                <tr><td colspan="6" style="text-align:center; color:var(--text-muted);">Đang tải…</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>

    <!-- ===================================================================
         TAB 4: ĐÁNH GIÁ MÔ HÌNH
         =================================================================== -->
    <div class="tab-content" id="tab4">
      <div class="tab-intro">
        <strong>④ Đánh giá và kiểm tra mô hình dự báo</strong> — So sánh dự báo với thực tế và theo dõi hiệu suất mô hình từng trạm.
      </div>
      <section class="insight-grid-2">
        <div class="insight-card">
          <h3>📊 Hiệu suất mô hình theo từng trạm</h3>
          <table class="perf-table">
            <thead>
              <tr>
                <th>Trạm</th>
                <th>MAE (rolling)</th>
                <th>Số điểm</th>
                <th>Đánh giá</th>
              </tr>
            </thead>
            <tbody id="perf-body">
              <tr><td colspan="4" style="text-align:center; color:var(--text-muted);">Đang tải…</td></tr>
            </tbody>
          </table>
        </div>
        <div class="insight-card">
          <h3>🎯 Dự báo vs Thực tế</h3>
          <div class="legend" style="margin-bottom:12px;">
            <div class="legend-item"><div class="box-blue"></div> Thực tế</div>
            <div class="legend-item"><div class="box-orange"></div> Dự báo (+1h)</div>
          </div>
          <canvas id="fc-chart" height="120"></canvas>
        </div>
      </section>
    </div>

    <!-- ===================================================================
         TAB 5: PHÂN TÍCH DỮ LIỆU
         =================================================================== -->
    <div class="tab-content" id="tab5">
      <div class="tab-intro">
        <strong>⑤ Phân tích dữ liệu và yếu tố ảnh hưởng</strong> — Biểu đồ ngày/đêm, độ đầy đủ dữ liệu và mức độ ảnh hưởng của các yếu tố.
      </div>
      <section class="insight-grid-2">
        <div class="insight-card">
          <h3>🌓 Ngày vs Đêm (7 ngày gần nhất)</h3>
          <div class="dn-bars">
            <div class="dn-bar-group">
              <div class="dn-bar-wrap"><div class="dn-bar day" id="dn-day-bar" style="height:4%;"></div></div>
              <div class="dn-label">☀️ Ban ngày (6h–18h)</div>
              <div class="dn-value"><span id="dn-day-val">—</span> <span class="dn-unit">µg/m³</span></div>
            </div>
            <div class="dn-bar-group">
              <div class="dn-bar-wrap"><div class="dn-bar night" id="dn-night-bar" style="height:4%;"></div></div>
              <div class="dn-label">🌙 Ban đêm (18h–6h)</div>
              <div class="dn-value"><span id="dn-night-val">—</span> <span class="dn-unit">µg/m³</span></div>
            </div>
          </div>
          <div id="dn-hint" style="text-align:center; font-size:12px; color:var(--text-muted); margin-top:12px;"></div>
        </div>
        <div class="insight-card">
          <h3>📦 Mức độ đầy đủ của dữ liệu (24h qua)</h3>
          <div id="completeness-list" style="max-height: 220px; overflow-y: auto;">
            <div style="color:var(--text-muted); font-size:13px;">Đang tải…</div>
          </div>
        </div>
      </section>
    </div>
  </main>

  <!-- Activity log -->
  <div id="activity-panel">
    <div class="activity-header">
      <span>Lịch sử thao tác</span>
      <span style="cursor:pointer; color:var(--text-muted);" onclick="document.getElementById('activity-panel').style.display='none'">✖</span>
    </div>
    <div class="activity-body" id="activity-list">Chưa có thao tác nào...</div>
  </div>
</div>

<script>
let state = { stations: {}, selected: null, isRegister: false, lastData: null };
let history = {};
let chart, fcChart, ws;

const $ = id => document.getElementById(id);
const fmt = (v, d=1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const hexToRgb = h => { const n = parseInt(h.replace("#",""),16); return `${(n>>16)&255},${(n>>8)&255},${n&255}`; };

// ===== TAB SWITCHING =====
function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-content").forEach(c => c.classList.toggle("active", c.id === tabId));
  // Resize charts in the activated tab
  setTimeout(() => {
    if (tabId === "tab1" && chart) chart.resize();
    if (tabId === "tab4" && fcChart) fcChart.resize();
  }, 40);
}
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
    logAction("SWITCH_TAB", `Chuyển tab ${btn.textContent.trim()}`);
  });
});

// ===== AQI INFO =====
function getAqiInfo(pm25) {
  if (pm25 == null || Number.isNaN(Number(pm25))) {
    return { level:"unknown", label:"—", color:"#94a3b8",
             advice:"Chưa có dữ liệu quan trắc." };
  }
  const v = Number(pm25);
  if (v <= 25) return { level:"good", label:"Tốt", color:"#22c55e",
    advice:"🌿 Không khí trong lành. Thích hợp cho mọi hoạt động ngoài trời." };
  if (v <= 50) return { level:"moderate", label:"Trung bình", color:"#f59e0b",
    advice:"⚠️ Nhóm nhạy cảm (trẻ em, người già, hen suyễn) nên hạn chế vận động mạnh ngoài trời." };
  if (v <= 80) return { level:"unhealthy", label:"Kém", color:"#ef4444",
    advice:"😷 Khuyến nghị hạn chế hoạt động ngoài trời. Đeo khẩu trang khi ra ngoài." };
  return { level:"very_unhealthy", label:"Rất kém", color:"#a855f7",
    advice:"🚫 Ở trong nhà, đóng cửa sổ. Sử dụng máy lọc không khí nếu có." };
}

// ===== THEME =====
function chartTheme() {
  const dark = document.body.classList.contains("dark");
  return { grid: dark ? "#334155" : "#e2e8f0",
           tick: dark ? "#94a3b8" : "#64748b",
           title: dark ? "#f1f5f9" : "#0f172a" };
}
function applyChartTheme(dark) {
  const grid = dark ? "#334155" : "#e2e8f0";
  const tick = dark ? "#94a3b8" : "#64748b";
  const text = dark ? "#f1f5f9" : "#0f172a";
  [chart, fcChart].forEach(c => {
    if (!c) return;
    if (c.options.scales.x) {
      c.options.scales.x.grid.color = grid;
      c.options.scales.x.ticks.color = tick;
    }
    if (c.options.scales.y) {
      c.options.scales.y.grid.color = grid;
      c.options.scales.y.ticks.color = tick;
      if (c.options.scales.y.title) c.options.scales.y.title.color = text;
    }
    if (c.options.plugins?.legend?.labels) c.options.plugins.legend.labels.color = text;
    c.update("none");
  });
}
function toggleTheme() {
  const isDark = document.body.classList.toggle("dark");
  localStorage.setItem("aq_theme", isDark ? "dark" : "light");
  $("theme-toggle").textContent = isDark ? "☀️" : "🌙";
  applyChartTheme(isDark);
}
function initTheme() {
  if (localStorage.getItem("aq_theme") === "dark") {
    document.body.classList.add("dark");
    $("theme-toggle").textContent = "☀️";
  }
}

// ===== AUTH =====
function toggleAuthMode() {
  state.isRegister = !state.isRegister;
  $("auth-title").textContent = state.isRegister ? "Đăng Ký" : "Đăng Nhập";
  $("auth-btn").textContent = state.isRegister ? "Tạo Tài Khoản" : "Đăng Nhập";
  $("toggle-text").textContent = state.isRegister ? "Đã có tài khoản?" : "Chưa có tài khoản?";
  $("confirm-password").style.display = state.isRegister ? "block" : "none";
  $("confirm-password").value = "";
}
async function handleAuth() {
  const user = $("username").value, pass = $("password").value, cp = $("confirm-password").value;
  if (!user || !pass) return alert("Vui lòng nhập đủ thông tin");
  if (state.isRegister && pass !== cp) return alert("Mật khẩu nhập lại không khớp!");
  const url = state.isRegister ? "/api/v1/auth/register" : "/api/v1/auth/login";
  const res = await fetch(url, { method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({username:user, password:pass})});
  const data = await res.json();
  if (res.ok) {
    if (state.isRegister) { alert("Đăng ký thành công! Hãy đăng nhập."); toggleAuthMode(); }
    else {
      localStorage.setItem("aq_token", data.token);
      localStorage.setItem("aq_user", data.username);
      initApp();
    }
  } else alert(data.detail || "Lỗi xác thực");
}
async function handleLogout() {
  const t = localStorage.getItem("aq_token");
  if (t) await fetch("/api/v1/auth/logout", {method:"POST", headers:{"Authorization":`Bearer ${t}`}});
  localStorage.removeItem("aq_token");
  localStorage.removeItem("aq_user");
  location.reload();
}
function logAction(action, details) {
  const t = localStorage.getItem("aq_token"); if (!t) return;
  fetch("/api/v1/activity/log", { method:"POST",
    headers:{"Content-Type":"application/json","Authorization":`Bearer ${t}`},
    body: JSON.stringify({action, details})
  }).then(() => loadActivities());
}
async function loadActivities() {
  const t = localStorage.getItem("aq_token"); if (!t) return;
  const res = await fetch("/api/v1/activity/recent", {headers:{"Authorization":`Bearer ${t}`}});
  if (res.ok) {
    const data = await res.json();
    $("activity-list").innerHTML = data.map(a => `
      <div class="activity-item">
        <div class="act-name">${a.action}</div>
        <div style="color:var(--text); margin: 2px 0;">${a.details}</div>
        <div class="act-time">${new Date(a.timestamp).toLocaleString('vi-VN')}</div>
      </div>`).join("") || "Chưa có thao tác nào...";
  }
}

// ===== CHARTS =====
function initChart() {
  const t = chartTheme();
  chart = new Chart($("chart"), {
    type: "line",
    data: { labels: [], datasets: [
      { label:"Quan trắc", data:[], borderColor:"#0ea5e9", backgroundColor:"rgba(14,165,233,0.1)",
        fill:true, tension:0.4, pointRadius:0, borderWidth:2 },
      { label:"Dự báo + 1h", data:[], borderColor:"#f59e0b", backgroundColor:"transparent",
        fill:false, tension:0.4, pointRadius:0, borderWidth:2, borderDash:[5,5] }
    ]},
    options: { responsive:true, plugins:{ legend:{display:false} },
      scales: {
        x:{ ticks:{color:t.tick, maxTicksLimit:10}, grid:{color:t.grid} },
        y:{ ticks:{color:t.tick}, grid:{color:t.grid},
            title:{display:true, text:"PM2.5 (µg/m³)", color:t.title} }
      }
    }
  });
}
function initFcChart() {
  const t = chartTheme();
  fcChart = new Chart($("fc-chart"), {
    type: "line",
    data: { labels: [], datasets: [
      { label:"Thực tế", data:[], borderColor:"#0ea5e9", backgroundColor:"rgba(14,165,233,0.1)",
        fill:true, tension:0.4, pointRadius:2, borderWidth:2 },
      { label:"Dự báo (+1h)", data:[], borderColor:"#f59e0b", backgroundColor:"transparent",
        fill:false, tension:0.4, pointRadius:2, borderWidth:2, borderDash:[5,5] }
    ]},
    options: { responsive:true, plugins:{ legend:{display:false} },
      scales: {
        x:{ ticks:{color:t.tick, maxTicksLimit:8}, grid:{color:t.grid} },
        y:{ ticks:{color:t.tick}, grid:{color:t.grid},
            title:{display:true, text:"PM2.5 (µg/m³)", color:t.title} }
      }
    }
  });
}

// ===== ALERTS =====
let alertDismissed = false, alertTimer = null;
function showAlert(msg, danger) {
  if (alertDismissed) return;
  const b = $("alert-banner");
  b.className = "alert-banner" + (danger ? " danger" : "");
  $("alert-text").textContent = msg;
  b.style.display = "flex";
}
function hideAlert() { if (!alertDismissed) $("alert-banner").style.display = "none"; }
function dismissAlert() {
  alertDismissed = true;
  $("alert-banner").style.display = "none";
  clearTimeout(alertTimer);
  alertTimer = setTimeout(() => { alertDismissed = false; }, 30000);
}

// ===== MAIN UPDATE =====
function updateUI(data) {
  state.lastData = data;
  $("sequence").textContent = data.sequence || 0;
  $("station-count").textContent = `${Object.keys(data.stations).length}/12`;
  if (data.metrics?.best_model) $("model-name").textContent = data.metrics.best_model;
  const tok = localStorage.getItem("aq_token");
  if (tok) $("session-token").textContent = tok.substring(0, 16) + "...";
  state.stations = data.stations;
  $("update-time").textContent = `Cập nhật ${new Date().toLocaleTimeString('vi-VN')}`;
  const sel = $("station-select");
  const names = Object.keys(state.stations).sort();
  if (sel.options.length === 0 && names.length > 0) {
    sel.innerHTML = names.map(n => `<option value="${n}">${n}</option>`).join("");
    state.selected = names[0];
    sel.value = state.selected;
  }
  renderStation();
  renderTab1();
  renderTab2(data);
  renderTab3(data);
  renderTab4(data);
  renderTab5(data);
  checkAlert();
}

// ===== TAB 1 =====
function renderStation() {
  if (!state.selected) return;
  const s = state.stations[state.selected];
  if (!s) return;
  $("obs-value").textContent = fmt(s.observation?.pm25, 1);
  $("fc-value").textContent = fmt(s.forecast, 1);
  if (!history[state.selected]) history[state.selected] = [];
  const obs = s.observation?.pm25, fc = s.forecast;
  const last = history[state.selected][history[state.selected].length - 1];
  if (!last || last.time !== s.observation?.time) {
    if (obs != null) {
      history[state.selected].push({time: s.observation?.time, obs, fc});
      if (history[state.selected].length > 50) history[state.selected].shift();
    }
  }
  const buf = history[state.selected] || [];
  chart.data.labels = buf.map(p => {
    const t = p.time ? new Date(p.time) : null;
    return t ? `${String(t.getDate()).padStart(2,"0")}/${String(t.getMonth()+1).padStart(2,"0")} ${String(t.getHours()).padStart(2,"0")}:00` : "";
  });
  chart.data.datasets[0].data = buf.map(p => p.obs);
  chart.data.datasets[1].data = buf.map(p => p.fc);
  chart.update("none");
}

function renderTab1() {
  if (!state.selected) return;
  const s = state.stations[state.selected];
  if (!s) return;
  const aqi = getAqiInfo(s.observation?.pm25);
  $("aqi-dot").style.background = aqi.color;
  $("aqi-dot").style.boxShadow = `0 0 0 4px ${aqi.color}33`;
  $("aqi-label").textContent = `${aqi.label} (${aqi.level.toUpperCase()})`;
  $("aqi-label").style.color = aqi.color;
  const ha = $("health-advice");
  ha.innerHTML = `<strong>💡 Lời khuyên:</strong> ${aqi.advice}`;
  ha.style.borderLeftColor = aqi.color;
  ha.style.background = `rgba(${hexToRgb(aqi.color)}, 0.08)`;
  const tr = s.trend || {};
  const dir = tr.direction || "stable";
  const change = tr.change != null ? Number(tr.change) : 0;
  const box = $("trend-box");
  box.className = "trend-box " + dir;
  const arrow = dir === "rising" ? "↑" : dir === "falling" ? "↓" : "→";
  $("trend-arrow").textContent = arrow;
  let txt = "";
  if (dir === "rising") txt = `Xu hướng TĂNG (${change >= 0 ? "+" : ""}${change.toFixed(1)} µg/m³ so với 6h trước)`;
  else if (dir === "falling") txt = `Xu hướng GIẢM (${change.toFixed(1)} µg/m³ so với 6h trước)`;
  else txt = "Xu hướng ổn định";
  $("trend-text").textContent = txt;
  $("mae-value").textContent = (s.rolling_mae != null ? s.rolling_mae.toFixed(2) : "—") + " µg/m³";
}

// ===== TAB 2 =====
function renderTab2(data) {
  // Big alert card
  if (state.selected && state.stations[state.selected]) {
    const s = state.stations[state.selected];
    const aqi = getAqiInfo(s.observation?.pm25);
    const card = $("big-alert-card");
    card.className = "big-alert-card " + aqi.level;
    $("big-alert-icon").textContent = aqi.level === "good" ? "✅" :
                                      aqi.level === "moderate" ? "⚠️" :
                                      aqi.level === "unhealthy" ? "😷" :
                                      aqi.level === "very_unhealthy" ? "🚫" : "ℹ️";
    $("big-alert-title").textContent = `${s.observation?.pm25 != null ? fmt(s.observation.pm25, 1) + " µg/m³ — " : ""}${aqi.label}`;
    const threshold = Number($("threshold-input").value) || 50;
    $("big-alert-subtitle").textContent = `Ngưỡng cảnh báo: ${threshold} µg/m³ • Trạm: ${state.selected}`;
    const obs = s.observation?.pm25, fc = s.forecast;
    let body = `<div style="margin-bottom:8px;"><strong>💡 Lời khuyên:</strong> ${aqi.advice}</div>`;
    if (obs != null && obs > threshold) {
      body += `<div style="color:#dc2626; font-weight:700;">⚠️ PM2.5 quan trắc hiện tại đã vượt ngưỡng ${(obs - threshold).toFixed(1)} µg/m³.</div>`;
    }
    if (fc != null && fc > threshold) {
      body += `<div style="color:#d97706; font-weight:700;">📈 Dự báo giờ tới (${fmt(fc,1)} µg/m³) có thể vượt ngưỡng.</div>`;
    }
    if ((obs == null || obs <= threshold) && (fc == null || fc <= threshold)) {
      body += `<div style="color:#16a34a; font-weight:700;">✅ Cả giá trị hiện tại và dự báo đều dưới ngưỡng cảnh báo.</div>`;
    }
    $("big-alert-body").innerHTML = body;
  }

  // Trend table
  const status = data.station_status || [];
  if (!status.length) return;
  const rows = [...status].sort((a, b) => {
    const dirOrder = { rising: 0, stable: 1, falling: 2 };
    return (dirOrder[a.trend] ?? 1) - (dirOrder[b.trend] ?? 1);
  });
  $("trend-table-body").innerHTML = rows.map(r => {
    const sym = r.trend === "rising" ? "↑" : r.trend === "falling" ? "↓" : "→";
    const cls = r.trend === "rising" ? "st-trend-r" : r.trend === "falling" ? "st-trend-f" : "st-trend-s";
    const aqi = getAqiInfo(r.pm25);
    return `<tr onclick="selectStation('${r.station}')">
      <td class="st-name">${r.station}</td>
      <td><span class="rank-dot" style="background:${aqi.color}; display:inline-block; margin-right:6px;"></span>${fmt(r.pm25, 1)}</td>
      <td class="${cls}">${sym} ${r.trend === "rising" ? "Tăng" : r.trend === "falling" ? "Giảm" : "Ổn định"}</td>
      <td class="${cls}">${r.trend_change >= 0 ? "+" : ""}${Number(r.trend_change).toFixed(1)}</td>
    </tr>`;
  }).join("");

  // Rising stations
  const rising = status.filter(r => r.trend === "rising").sort((a, b) => b.trend_change - a.trend_change);
  if (!rising.length) {
    $("rising-list").innerHTML = `<div style="color:#16a34a; font-weight:600; padding:14px; border-radius:8px; background:rgba(34,197,94,0.1);">
      ✅ Không có trạm nào đang có xu hướng tăng đáng kể. Chất lượng không khí đang ổn định.
    </div>`;
  } else {
    $("rising-list").innerHTML = rising.map(r => {
      const color = getAqiInfo(r.pm25).color;
      return `<div style="padding:12px; border-radius:8px; background:rgba(239,68,68,0.08); margin-bottom:8px; border-left:3px solid #ef4444; cursor:pointer;" onclick="selectStation('${r.station}')">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <div style="font-weight:700; color:var(--text);">${r.station}</div>
          <div style="color:#dc2626; font-weight:800;">↑ +${r.trend_change.toFixed(1)} µg/m³</div>
        </div>
        <div style="font-size:12px; color:var(--text-muted); margin-top:4px;">
          PM2.5 hiện tại: <span style="color:${color}; font-weight:700;">${fmt(r.pm25, 1)} µg/m³</span> — đang tăng lên!
        </div>
      </div>`;
    }).join("");
  }
}

// ===== TAB 3 =====
function renderTab3(data) {
  const rk = data.rankings || {};
  const renderList = (arr, cls) => (arr && arr.length)
    ? arr.map((r, i) => {
        const c = getAqiInfo(r.pm25).color;
        return `<div class="rank-item ${cls}">
          <div class="rank-pos">${i+1}</div>
          <span class="rank-dot" style="background:${c};"></span>
          <span class="rank-name">${r.station}</span>
          <span class="rank-value" style="color:${c};">${fmt(r.pm25, 1)}</span>
        </div>`;
      }).join("")
    : `<div style="color:var(--text-muted); font-size:13px;">Đang tải…</div>`;
  $("rank-best").innerHTML = renderList(rk.best || [], "best");
  $("rank-worst").innerHTML = renderList(rk.worst || [], "worst");

  const list = data.station_status || [];
  if (!list.length) return;
  $("station-status-body").innerHTML = list.map(r => {
    const aqi = getAqiInfo(r.pm25);
    const trendSym = r.trend === "rising" ? "↑" : r.trend === "falling" ? "↓" : "→";
    const trendCls = r.trend === "rising" ? "st-trend-r" : r.trend === "falling" ? "st-trend-f" : "st-trend-s";
    const pct = Number(r.data_pct) || 0;
    const pctCls = pct >= 80 ? "" : pct >= 50 ? "mid" : "low";
    const isSel = r.station === state.selected ? "background:rgba(14,165,233,0.12);" : "";
    return `<tr style="cursor:pointer; ${isSel}" onclick="selectStation('${r.station}')">
      <td class="st-name">${r.station}</td>
      <td><span class="rank-dot" style="background:${aqi.color}; display:inline-block; margin-right:6px;"></span><b>${fmt(r.pm25,1)}</b></td>
      <td>${fmt(r.forecast,1)}</td>
      <td style="color:${aqi.color}; font-weight:700; font-size:11px;">${aqi.label}</td>
      <td class="${trendCls}">${trendSym} ${r.trend_change >= 0 ? "+" : ""}${Number(r.trend_change).toFixed(1)}</td>
      <td>
        <span class="data-bar-bg"><span class="data-bar-fill ${pctCls}" style="width:${pct}%; display:block; height:100%;"></span></span>
        <span style="font-size:11px; margin-left:4px;">${pct.toFixed(0)}%</span>
      </td>
    </tr>`;
  }).join("");
}

// ===== TAB 4 =====
function renderTab4(data) {
  const list = data.station_status || [];
  if (!list.length) return;
  const rows = list.filter(r => r.rolling_mae != null).sort((a, b) => a.rolling_mae - b.rolling_mae);
  if (!rows.length) {
    $("perf-body").innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--text-muted);">Chưa có dữ liệu (cần quan trắc thêm)</td></tr>`;
  } else {
    $("perf-body").innerHTML = rows.map(r => {
      const mae = Number(r.rolling_mae);
      let cls = "badge-good", label = "Tốt";
      if (mae > 10) { cls = "badge-poor"; label = "Kém"; }
      else if (mae > 5) { cls = "badge-fair"; label = "Trung bình"; }
      return `<tr>
        <td class="st-name">${r.station}</td>
        <td>${mae.toFixed(2)} µg/m³</td>
        <td>${r.data_pct ? Math.round(r.data_pct * 0.24) : 0}</td>
        <td><span class="${cls}">${label}</span></td>
      </tr>`;
    }).join("");
  }
  const rec = ((data.fc_vs_actual || {})[state.selected] || []).slice(-30);
  fcChart.data.labels = rec.map(r => {
    const t = new Date(r.time);
    return `${String(t.getHours()).padStart(2,"0")}:00`;
  });
  fcChart.data.datasets[0].data = rec.map(r => r.actual);
  fcChart.data.datasets[1].data = rec.map(r => r.forecast);
  fcChart.update("none");
}

// ===== TAB 5 =====
function renderTab5(data) {
  const dn = data.day_night || {day: 0, night: 0};
  const mx = Math.max(dn.day || 0, dn.night || 0, 1);
  $("dn-day-bar").style.height = `${((dn.day||0) / mx) * 100}%`;
  $("dn-night-bar").style.height = `${((dn.night||0) / mx) * 100}%`;
  $("dn-day-val").textContent = fmt(dn.day, 1);
  $("dn-night-val").textContent = fmt(dn.night, 1);
  const hint = $("dn-hint");
  if (dn.day > 0 && dn.night > 0) {
    const better = dn.day < dn.night ? "ban ngày" : "ban đêm";
    const worse = dn.day < dn.night ? "ban đêm" : "ban ngày";
    hint.innerHTML = `✨ Không khí <strong>${better}</strong> trong lành hơn <strong>${worse}</strong>.`;
  } else hint.innerHTML = "";

  const list = data.station_status || [];
  if (!list.length) return;
  const sorted = [...list].sort((a, b) => (b.data_pct||0) - (a.data_pct||0));
  $("completeness-list").innerHTML = sorted.map(r => {
    const pct = Number(r.data_pct) || 0;
    const color = pct >= 80 ? "#22c55e" : pct >= 50 ? "#f59e0b" : "#ef4444";
    return `<div class="comp-row">
      <span class="comp-name" title="${r.station}">${r.station}</span>
      <span class="comp-bar-bg"><span class="comp-bar-fill" style="width:${pct}%; background:${color}; display:block;"></span></span>
      <span class="comp-pct">${pct.toFixed(0)}%</span>
    </div>`;
  }).join("");
}

// ===== ALERT =====
function checkAlert() {
  if (!state.selected) return;
  const s = state.stations[state.selected];
  if (!s) return;
  const threshold = Number($("threshold-input").value) || 50;
  const obs = s.observation?.pm25, fc = s.forecast;
  const obsExceed = obs != null && obs > threshold;
  const fcExceed = fc != null && fc > threshold;
  if (obsExceed || fcExceed) {
    let msg;
    if (obsExceed && fcExceed) msg = `PM2.5 tại ${state.selected} hiện tại (${fmt(obs,1)}) và dự báo (${fmt(fc,1)}) đều vượt ngưỡng ${threshold} µg/m³.`;
    else if (obsExceed) msg = `PM2.5 tại ${state.selected} hiện tại (${fmt(obs,1)}) đã vượt ngưỡng ${threshold} µg/m³.`;
    else msg = `Dự báo PM2.5 tại ${state.selected} giờ tới (${fmt(fc,1)}) sẽ vượt ngưỡng ${threshold} µg/m³.`;
    showAlert(msg, (obs > 80 || fc > 80));
  } else hideAlert();
}

function selectStation(name) {
  state.selected = name;
  $("station-select").value = name;
  renderStation();
  renderTab1();
  if (state.lastData) {
    renderTab2(state.lastData);
    renderTab3(state.lastData);
    renderTab4(state.lastData);
  }
  checkAlert();
  logAction("CHANGE_STATION", `Xem trạm ${name}`);
}

function connectWS() {
  const token = localStorage.getItem("aq_token");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/v1/live?token=${token}`);
  ws.onopen = () => {
    $("status-badge").innerHTML = '<span style="width:8px;height:8px;background:#22c55e;border-radius:50%;"></span> Realtime';
    $("status-badge").style.backgroundColor = "#dcfce7";
    $("status-badge").style.color = "#166534";
  };
  ws.onclose = () => {
    $("status-badge").innerHTML = '<span style="width:8px;height:8px;background:#ef4444;border-radius:50%;"></span> Disconnected';
    $("status-badge").style.backgroundColor = "#fee2e2";
    $("status-badge").style.color = "#991b1b";
    setTimeout(connectWS, 3000);
  };
  ws.onmessage = e => updateUI(JSON.parse(e.data));
}

function initApp() {
  const tok = localStorage.getItem("aq_token");
  const usr = localStorage.getItem("aq_user");
  if (!tok || !usr) {
    $("auth-screen").style.display = "flex";
    $("app-screen").style.display = "none";
    return;
  }
  $("auth-screen").style.display = "none";
  $("app-screen").style.display = "block";
  $("current-user").textContent = usr;

  initTheme();
  initChart();
  initFcChart();
  loadActivities();
  connectWS();

  $("station-select").addEventListener("change", e => selectStation(e.target.value));
  $("threshold-input").addEventListener("change", () => {
    alertDismissed = false;
    checkAlert();
    if (state.lastData) renderTab2(state.lastData);
    logAction("CHANGE_THRESHOLD", `Ngưỡng cảnh báo = ${$("threshold-input").value} µg/m³`);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  if (localStorage.getItem("aq_theme") === "dark") {
    document.body.classList.add("dark");
  }
  initApp();
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, log_level="info", reload=False)

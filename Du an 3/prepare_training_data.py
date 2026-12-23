
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "observations"
OUTPUT = ROOT / "data" / "training_features.parquet"

# 1. Đọc và ghép tất cả file CSV của các trạm
csv_files = sorted(INPUT_DIR.glob("PRSA_Data_*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"Khong tim thay file CSV trong: {INPUT_DIR}"
    )

frames = []

for file in csv_files:
    df_part = pd.read_csv(file)

    # Tên trạm lấy từ tên file CSV
    station = file.name.replace("PRSA_Data_", "")
    station = station.replace("_20130301-20170228.csv", "")

    # Tạo thời gian từ các cột năm, tháng, ngày, giờ
    df_part["source_datetime"] = pd.to_datetime(
        df_part[["year", "month", "day", "hour"]]
        .rename(columns={
            "year": "year",
            "month": "month",
            "day": "day",
            "hour": "hour",
        })
    )

    df_part["station"] = station
    frames.append(df_part)

df = pd.concat(frames, ignore_index=True)

print("Số file CSV:", len(csv_files))
print("Số dòng dữ liệu gốc:", len(df))

# 2. Chuẩn hóa tên cột
df = df.rename(columns={
    "TEMP": "temperature",
    "PRES": "pressure",
    "DEWP": "dew_point",
    "RAIN": "rain",
    "WSPM": "wind_speed",
    "PM2.5": "pm25",
    "PM10": "pm10",
    "SO2": "so2",
    "NO2": "no2",
    "CO": "co",
    "O3": "o3",
})

measurements = [
    "pm25", "pm10", "so2", "no2", "co", "o3",
    "temperature", "pressure", "dew_point", "rain",
    "wind_speed",
]

# Đảm bảo các cột đo lường là số
for col in measurements:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Sắp xếp và điền thiếu bằng dữ liệu quá khứ cùng trạm
df = df.sort_values(
    ["station", "source_datetime"]
).reset_index(drop=True)

df[measurements] = (
    df.groupby("station")[measurements].ffill()
)

# 4. Tạo đặc trưng thời gian
dt = df["source_datetime"]

df["hour"] = dt.dt.hour
df["day_of_week"] = dt.dt.dayofweek
df["month"] = dt.dt.month

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

df["month_sin"] = np.sin(
    2 * np.pi * (df["month"] - 1) / 12
)
df["month_cos"] = np.cos(
    2 * np.pi * (df["month"] - 1) / 12
)

# 5. Tạo đặc trưng trễ và thống kê PM2.5
grouped = df.groupby("station", sort=False)

for lag in [1, 2, 3, 6, 12, 24]:
    df[f"pm25_lag_{lag}"] = grouped["pm25"].shift(lag)

past_pm25 = df.groupby("station", sort=False)["pm25"].shift(1)

for window in [3, 6, 12, 24]:
    rolling = past_pm25.groupby(df["station"], sort=False).rolling(window)

    df[f"pm25_roll_mean_{window}"] = (
        rolling.mean().reset_index(level=0, drop=True)
    )
    df[f"pm25_roll_std_{window}"] = (
        rolling.std().reset_index(level=0, drop=True)
    )

# 6. Dự đoán PM2.5 của giờ tiếp theo, trong cùng trạm
df["pm25_target"] = (
    df.groupby("station", sort=False)["pm25"].shift(-1)
)

# 7. Loại bỏ dòng thiếu dữ liệu cần thiết
df = df.dropna(
    subset=measurements
    + [
        "pm25_lag_24",
        "pm25_roll_mean_24",
        "pm25_roll_std_24",
        "pm25_target",
    ]
).reset_index(drop=True)

# 8. Lưu dữ liệu huấn luyện
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUTPUT, index=False)

print("Số dòng sau xử lý:", len(df))
print("Kích thước dữ liệu:", df.shape)
print("Đã lưu tại:", OUTPUT)

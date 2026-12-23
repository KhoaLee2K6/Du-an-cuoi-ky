
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Xác định đường dẫn
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "training_features.parquet"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

# 2. Đọc dữ liệu
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Khong tim thay: {DATA_PATH}")

data = pd.read_parquet(DATA_PATH)
data["source_datetime"] = pd.to_datetime(data["source_datetime"])
data = data.sort_values("source_datetime").reset_index(drop=True)

print("Kich thuoc du lieu:", data.shape)

# 3. Chọn các biến đầu vào
exclude = {
    "pm25_target",
    "source_datetime",
    "station",
    "wd",
    "No",
}

feature_columns = [
    col for col in data.columns
    if col not in exclude
    and pd.api.types.is_numeric_dtype(data[col])
]

# Chỉ giữ các dòng có đủ dữ liệu
data = data.dropna(
    subset=feature_columns + ["pm25_target"]
).copy()

# 4. Chia tập dữ liệu theo thời gian
train = data[
    data["source_datetime"] <= "2015-12-31 23:00:00"
]
valid = data[
    (data["source_datetime"] > "2015-12-31 23:00:00")
    & (data["source_datetime"] <= "2016-08-31 23:00:00")
]
test = data[
    data["source_datetime"] > "2016-08-31 23:00:00"
]

if train.empty or valid.empty or test.empty:
    raise ValueError(
        f"Tap du lieu bi rong: train={len(train)}, "
        f"valid={len(valid)}, test={len(test)}. "
        "Hay kiem tra khoang thoi gian cua du lieu."
    )

X_train = train[feature_columns]
y_train = train["pm25_target"]

X_valid = valid[feature_columns]
y_valid = valid["pm25_target"]

X_test = test[feature_columns]
y_test = test["pm25_target"]

print("So dong train:", len(train))
print("So dong validation:", len(valid))
print("So dong test:", len(test))
print("So bien dau vao:", len(feature_columns))

# 5. Huấn luyện mô hình
model = HistGradientBoostingRegressor(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    random_state=42,
    early_stopping=True,
)

print("Bat dau huan luyen...")
model.fit(X_train, y_train)

# 6. Đánh giá trên tập validation
valid_pred = model.predict(X_valid)

valid_metrics = {
    "MAE": float(mean_absolute_error(y_valid, valid_pred)),
    "RMSE": float(mean_squared_error(y_valid, valid_pred) ** 0.5),
    "R2": float(r2_score(y_valid, valid_pred)),
}

print("\nKet qua validation:")
for name, value in valid_metrics.items():
    print(f"{name}: {value:.4f}")

# 7. Đánh giá trên tập test
test_pred = model.predict(X_test)

test_metrics = {
    "MAE": float(mean_absolute_error(y_test, test_pred)),
    "RMSE": float(mean_squared_error(y_test, test_pred) ** 0.5),
    "R2": float(r2_score(y_test, test_pred)),
}

print("\nKet qua test:")
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")

# 8. Lưu mô hình và thông tin cần thiết
joblib.dump(model, ARTIFACTS / "model.joblib")

with open(
    ARTIFACTS / "feature_columns.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(feature_columns, f, ensure_ascii=False, indent=2)

with open(
    ARTIFACTS / "metrics.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        {"validation": valid_metrics, "test": test_metrics},
        f,
        ensure_ascii=False,
        indent=2,
    )

print("\nDa luu cac tep:")
print(ARTIFACTS / "model.joblib")
print(ARTIFACTS / "feature_columns.json")
print(ARTIFACTS / "metrics.json")

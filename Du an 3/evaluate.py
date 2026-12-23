
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# 1. Khai bao duong dan
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DATA_PATH = ROOT / "data" / "training_features.parquet"
MODEL_PATH = ARTIFACTS / "model.joblib"
FEATURE_PATH = ARTIFACTS / "feature_columns.json"

# 2. Kiem tra cac tep can thiet
for path in [DATA_PATH, MODEL_PATH, FEATURE_PATH]:
    if not path.exists():
        raise FileNotFoundError(
            f"Khong tim thay {path}. "
            "Hay chay python training\\train_models.py truoc."
        )

# 3. Doc du lieu, danh sach cot va mo hinh
data = pd.read_parquet(DATA_PATH)
data["source_datetime"] = pd.to_datetime(
    data["source_datetime"]
)

feature_columns = json.loads(
    FEATURE_PATH.read_text(encoding="utf-8")
)
model = joblib.load(MODEL_PATH)

# 4. Chia du lieu theo thoi gian
TRAIN_END = pd.Timestamp("2015-12-31 23:00:00")
VALID_END = pd.Timestamp("2016-08-31 23:00:00")

data = data.dropna(
    subset=feature_columns + ["pm25_target"]
).copy()

dt = data["source_datetime"]

valid = data[
    (dt > TRAIN_END) & (dt <= VALID_END)
].copy()

test = data[dt > VALID_END].copy()

if valid.empty or test.empty:
    raise ValueError(
        f"Tap validation/test rong: "
        f"validation={len(valid)}, test={len(test)}"
    )

# 5. Ham tinh cac chi so
def evaluate(name, model, frame):
    X = frame[feature_columns]
    y = frame["pm25_target"]
    prediction = model.predict(X)

    return {
        "model": name,
        "samples": len(frame),
        "MAE": float(mean_absolute_error(y, prediction)),
        "RMSE": float(mean_squared_error(y, prediction) ** 0.5),
        "R2": float(r2_score(y, prediction)),
    }

# 6. Danh gia validation va test
validation_metrics = evaluate("HistGradientBoosting", model, valid)
test_metrics = evaluate("HistGradientBoosting", model, test)

print("\nKET QUA VALIDATION:")
print(json.dumps(validation_metrics, indent=2, ensure_ascii=False))

print("\nKET QUA TEST:")
print(json.dumps(test_metrics, indent=2, ensure_ascii=False))

# 7. Luu ket qua
pd.DataFrame([validation_metrics]).to_csv(
    ARTIFACTS / "validation_metrics.csv",
    index=False,
)

pd.DataFrame([test_metrics]).to_csv(
    ARTIFACTS / "test_metrics.csv",
    index=False,
)

(ARTIFACTS / "metrics.json").write_text(
    json.dumps(
        {
            "validation": validation_metrics,
            "test": test_metrics,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\nDa luu ket qua danh gia vao thu muc artifacts.")

import pandas as pd
import os
import time
import joblib
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ==============================
# Step 0: 全局配置（CPU-only）
# ==============================

DATA_PATH = "trainset/ten_events_dataset1010.csv"
MODEL_DIR = "models"
TEST_SIZE = 0.3
RANDOM_STATE = 42

FEATURE_COLS = [
    "dx",
    "dy",
    "dz",
    "r1",
    "r2",
    "drz",
    "dphi",
    "dtheta",
    "distance",
    "length_ratio",
]

os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================
# Step 1: 读取数据
# ==============================

print(f"\n📂 Loading dataset from {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"✅ Samples: {len(df)}")
print("Label distribution:", Counter(df["label"]))

X = df[FEATURE_COLS]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# ==============================
# 通用评估函数
# ==============================


def evaluate_model(name, model, X_test, y_test, train_time):
    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    print(f"\n📊 {name} Results")
    print(f"⏱ Training time: {train_time:.2f}s")
    print(
        f"⚡ Inference time: {infer_time:.2f}s "
        f"({infer_time / len(X_test) * 1e6:.2f} µs / sample)"
    )
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))


# ==============================
# 1️⃣ XGBoost（CPU）
# ==============================

import xgboost as xgb

print("\n🚀 Training XGBoost (CPU)...")

xgb_params = {
    "tree_method": "hist",  # CPU 高效
    "device": "cpu",
    "objective": "binary:logistic",
    "learning_rate": 0.05,
    "max_depth": 8,
    "n_estimators": 500,
    "scale_pos_weight": 1.0,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

xgb_model = xgb.XGBClassifier(**xgb_params)

t0 = time.time()
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
t1 = time.time()

evaluate_model("XGBoost (CPU)", xgb_model, X_test, y_test, t1 - t0)

joblib.dump(xgb_model, f"{MODEL_DIR}/xgb_doublets_model1010_cpu.pkl")
xgb_model.save_model(f"{MODEL_DIR}/xgb_doublets_model1010_cpu.json")

# ==============================
# 2️⃣ Random Forest（CPU）
# ==============================

from sklearn.ensemble import RandomForestClassifier

print("\n🌲 Training Random Forest (CPU)...")

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

t0 = time.time()
rf.fit(X_train, y_train)
t1 = time.time()

evaluate_model("Random Forest (CPU)", rf, X_test, y_test, t1 - t0)
joblib.dump(rf, f"{MODEL_DIR}/rf_doublets_model1010_cpu.pkl")

# ==============================
# 3️⃣ LightGBM（CPU）(optional)
# ==============================

try:
    import lightgbm as lgb

    print("\n⚡ Training LightGBM (CPU)...")

    lgbm = lgb.LGBMClassifier(
        boosting_type="gbdt",
        objective="binary",
        metric="binary_logloss",
        num_leaves=64,
        max_depth=8,
        learning_rate=0.05,
        n_estimators=500,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        device="cpu",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    t0 = time.time()
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="binary_logloss",
    )
    t1 = time.time()

    evaluate_model("LightGBM (CPU)", lgbm, X_test, y_test, t1 - t0)
    joblib.dump(lgbm, f"{MODEL_DIR}/lgb_doublets_model1010_cpu.pkl")
except ModuleNotFoundError:
    print("\n⚠️ LightGBM not installed; skipping LightGBM training.")

# ==============================
# 4️⃣ MLP（CPU，浅层）
# ==============================

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

print("\n🧠 Training MLP (CPU, shallow)...")

mlp = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=1024,
                learning_rate_init=1e-3,
                max_iter=100,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=RANDOM_STATE,
                verbose=False,
            ),
        ),
    ]
)

t0 = time.time()
mlp.fit(X_train, y_train)
t1 = time.time()

evaluate_model("MLP (CPU)", mlp, X_test, y_test, t1 - t0)
joblib.dump(mlp, f"{MODEL_DIR}/mlp_doublets_model1010_cpu.pkl")

# ==============================
# Done
# ==============================

print("\n🏁 All CPU-only models trained and saved.")

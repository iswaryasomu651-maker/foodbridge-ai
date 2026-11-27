import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

base_dir = os.path.dirname(os.path.abspath(__file__))

candidate_paths = [
    os.path.join(base_dir, "data", "processed", "cleaned_ngo_pickups.csv"),
    r"C:\Users\iswar\data\processed\cleaned_ngo_pickups.csv",
]
pickup_path = next((p for p in candidate_paths if os.path.exists(p)), None)

if pickup_path is None:
  raise FileNotFoundError(
      "cleaned_ngo_pickups.csv not found! Please run preprocess_pickups.py"
      " first."
  )

df = pd.read_csv(pickup_path)
print("Loaded cleaned pickups dataset:", df.shape)

# 1. Drop post-event / leaky columns (only known AFTER pickup happens)
leaky_cols = ["pickup_minutes", "pickup_hours", "time_buffer_hours"]
df = df.drop(columns=[c for c in leaky_cols if c in df.columns])

# 2. Leak-free feature engineering (known at the time of donation post)
df["estimated_travel_hours"] = np.round(df["distance_km"] / 25.0, 3)
df["estimated_buffer_hours"] = np.round(
    df["remaining_hours_at_post"] - df["estimated_travel_hours"], 3
)
df["urgency_index"] = np.round(
    df["meals_donated"] / np.maximum(df["remaining_hours_at_post"], 0.2), 2
)
df["is_tight_window"] = (df["remaining_hours_at_post"] <= 2.0).astype(int)
df["large_batch_flag"] = (df["meals_donated"] >= 200).astype(int)

# 3. Define features & target
drop_cols = ["log_id", "delivered_on_time"]
feature_cols = [c for c in df.columns if c not in drop_cols]
target_col = "delivered_on_time"

print("Features used for training:", feature_cols)

X = df[feature_cols]
y = df[target_col]

categorical_cols = [
    c for c in ["area", "food_type", "ngo_name"] if c in feature_cols
]
numeric_cols = [c for c in feature_cols if c not in categorical_cols]

# 4. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# Handle class imbalance (since ~93% are on-time, ~7% delayed)
scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

best_name = None
best_auc = -1.0
best_pipeline = None

print("\n--- Leak-Free Pickup On-Time Model Evaluation ---")
for name, clf in models.items():
  pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
  pipe.fit(X_train, y_train)

  y_pred = pipe.predict(X_test)
  y_prob = pipe.predict_proba(X_test)[:, 1]

  acc = accuracy_score(y_test, y_pred)
  auc = roc_auc_score(y_test, y_prob)

  print(f"\n{name}:")
  print(f"  Accuracy : {acc:.4f}")
  print(f"  ROC-AUC  : {auc:.4f}")

  if auc > best_auc:
    best_auc = auc
    best_name = name
    best_pipeline = pipe

print(
    f"\nBest Leak-Free Pickup Model: {best_name} (ROC-AUC = {best_auc:.4f},"
    f" Test Rows = {len(y_test)})"
)

y_best_pred = best_pipeline.predict(X_test)
print("\nClassification Report (Best Pickup Model):")
print(classification_report(y_test, y_best_pred))

models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)
out_model_path = os.path.join(models_dir, "best_pickup_model.pkl")
joblib.dump(best_pipeline, out_model_path)
print("Saved leak-free pickup model to:", out_model_path)
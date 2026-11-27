import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load featured dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
featured_path = os.path.join(
    base_dir, "data", "processed", "featured_matching.csv"
)

if not os.path.exists(featured_path):
  raise FileNotFoundError(f"File not found: {featured_path}")

df = pd.read_csv(featured_path)
print("Loaded featured dataset:", df.shape)

# 2. Define features & target
drop_cols = ["donation_id", "matched_success"]
feature_cols = [c for c in df.columns if c not in drop_cols]
target_col = "matched_success"

X = df[feature_cols]
y = df[target_col]

categorical_cols = ["area", "food_type", "ngo_name"]
numeric_cols = [c for c in feature_cols if c not in categorical_cols]

# 3. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# 5. Candidate Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

best_name = None
best_auc = -1.0
best_pipeline = None

print("\n--- Model Evaluation Results ---")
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
    f"\nBest Model: {best_name} (ROC-AUC = {best_auc:.4f}, Test Rows ="
    f" {len(y_test)})"
)

# Detailed report for best model
y_best_pred = best_pipeline.predict(X_test)
print("\nClassification Report (Best Model):")
print(classification_report(y_test, y_best_pred))

# 6. Save best model
models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, "best_foodbridge_model.pkl")
joblib.dump(best_pipeline, model_path)
print("Saved best model to:", model_path)
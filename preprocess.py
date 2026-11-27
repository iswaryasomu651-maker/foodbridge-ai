import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
data_path = r"C:\Users\iswar\data\foodbridge_matching_10000.csv"
df = pd.read_csv(data_path)

print("Initial shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# 2. Remove duplicates & invalid values
df = df.drop_duplicates().copy()
df = df[
    (df["quantity_meals"] > 0)
    & (df["distance_km"] > 0)
    & (df["remaining_hours"] > 0)
    & (df["ngo_capacity_meals"] > 0)
].reset_index(drop=True)

# 3. Separate Features (X) and Target (y)
feature_cols = [
    "area",
    "food_type",
    "quantity_meals",
    "cooked_hours_ago",
    "shelf_life_hours",
    "remaining_hours",
    "ngo_name",
    "distance_km",
    "ngo_capacity_meals",
    "capacity_ratio",
    "vehicle_available",
    "past_pickup_rate",
]
target_col = "matched_success"

X = df[feature_cols]
y = df[target_col]

categorical_cols = ["area", "food_type", "ngo_name"]
numeric_cols = [
    "quantity_meals",
    "cooked_hours_ago",
    "shelf_life_hours",
    "remaining_hours",
    "distance_km",
    "ngo_capacity_meals",
    "capacity_ratio",
    "vehicle_available",
    "past_pickup_rate",
]

# 4. Preprocessing pipeline (Scaling numeric + One-Hot Encoding categorical)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# 5. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nCleaned shape:", df.shape)
print("X_train shape:", X_train.shape, "| X_test shape:", X_test.shape)
print("y_train counts:\n", y_train.value_counts())

# 6. Save cleaned dataset
out_dir = r"C:\Users\iswar\data\processed"
os.makedirs(out_dir, exist_ok=True)
cleaned_path = os.path.join(out_dir, "cleaned_matching.csv")
df.to_csv(cleaned_path, index=False)
print("\nSaved cleaned file to:", cleaned_path)
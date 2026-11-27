import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load pickups dataset
pickups_path = r"C:\Users\iswar\data\foodbridge_ngo_pickups_5000.csv"
df_pickups = pd.read_csv(pickups_path)

print("Initial pickups shape:", df_pickups.shape)
print("Missing values:\n", df_pickups.isnull().sum())

# 2. Remove duplicates & invalid records
df_pickups = df_pickups.drop_duplicates().copy()
df_pickups = df_pickups[
    (df_pickups["meals_donated"] > 0)
    & (df_pickups["distance_km"] > 0)
    & (df_pickups["remaining_hours_at_post"] > 0)
    & (df_pickups["pickup_minutes"] > 0)
].reset_index(drop=True)

# 3. Basic derived columns for cleaning/analysis
df_pickups["pickup_hours"] = (df_pickups["pickup_minutes"] / 60.0).round(2)
df_pickups["time_buffer_hours"] = (
    df_pickups["remaining_hours_at_post"] - df_pickups["pickup_hours"]
).round(2)

# 4. Features (X) and Target (y = delivered_on_time)
feature_cols = [
    "area",
    "food_type",
    "ngo_name",
    "meals_donated",
    "distance_km",
    "remaining_hours_at_post",
    "pickup_minutes",
    "pickup_hours",
    "time_buffer_hours",
]
target_col = "delivered_on_time"

X_p = df_pickups[feature_cols]
y_p = df_pickups[target_col]

categorical_cols = ["area", "food_type", "ngo_name"]
numeric_cols = [
    "meals_donated",
    "distance_km",
    "remaining_hours_at_post",
    "pickup_minutes",
    "pickup_hours",
    "time_buffer_hours",
]

preprocessor_pickups = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_p, y_p, test_size=0.2, random_state=42, stratify=y_p
)

print("\nCleaned pickups shape:", df_pickups.shape)
print("X_train_p shape:", X_train_p.shape, "| X_test_p shape:", X_test_p.shape)
print("delivered_on_time counts:\n", y_p.value_counts())

# 5. Save cleaned pickups file
out_dir = r"C:\Users\iswar\data\processed"
os.makedirs(out_dir, exist_ok=True)
cleaned_pickups_path = os.path.join(out_dir, "cleaned_ngo_pickups.csv")
df_pickups.to_csv(cleaned_pickups_path, index=False)
print("\nSaved cleaned pickups file to:", cleaned_pickups_path)
import os
import numpy as np
import pandas as pd

# Project root folder where this script lives
base_dir = os.path.dirname(os.path.abspath(__file__))

candidate_paths = [
    os.path.join(base_dir, "data", "processed", "cleaned_matching.csv"),
    r"C:\Users\iswar\OneDrive\Desktop\FoodBridge-AI\data\processed\cleaned_matching.csv",
    r"C:\Users\iswar\data\processed\cleaned_matching.csv",
]

cleaned_path = next((p for p in candidate_paths if os.path.exists(p)), None)

if cleaned_path is None:
  raise FileNotFoundError(
      "cleaned_matching.csv not found! Please run preprocess.py first and save"
      " cleaned_matching.csv into data/processed/."
  )

df = pd.read_csv(cleaned_path)
print("Loaded from:", cleaned_path)
print("Loaded cleaned data shape:", df.shape)

# 2. Quick EDA Summary
print("\n--- Average Metrics by matched_success ---")
summary_cols = [
    "quantity_meals",
    "remaining_hours",
    "distance_km",
    "capacity_ratio",
    "vehicle_available",
    "past_pickup_rate",
]
print(df.groupby("matched_success")[summary_cols].mean().round(2))

print("\n--- Match Success Rate by Area (%) ---")
print(
    (df.groupby("area")["matched_success"].mean() * 100)
    .round(1)
    .sort_values(ascending=False)
)

# 3. Feature Engineering
df["urgency_score"] = np.round(
    df["quantity_meals"] / np.maximum(df["remaining_hours"], 0.2), 2
)
df["is_nearby"] = (df["distance_km"] <= 6.0).astype(int)
df["is_safe_freshness"] = (df["remaining_hours"] >= 2.0).astype(int)
df["logistics_readiness"] = (
    (df["vehicle_available"] == 1) & (df["capacity_ratio"] >= 0.8)
).astype(int)

# 4. Save feature-engineered dataset inside FoodBridge-AI/data/processed/
out_dir = os.path.join(base_dir, "data", "processed")
os.makedirs(out_dir, exist_ok=True)
featured_path = os.path.join(out_dir, "featured_matching.csv")
df.to_csv(featured_path, index=False)

print("\nNew features added! Updated shape:", df.shape)
print("Saved featured dataset to:", featured_path)
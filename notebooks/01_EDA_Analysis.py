"""
Traffic Demand Prediction - EDA & Visual Analysis
=================================================
Run this in Jupyter: %run 01_EDA_Analysis.py
Or convert to notebook: jupytext --to notebook 01_EDA_Analysis.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import DATA_DIR

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")
%matplotlib inline

# ─── 1. Load Data ────────────────────────────────────────────────
data_path = DATA_DIR / "traffic_dataset.csv"
if data_path.exists():
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
else:
    print("Dataset not found. Generate it first: python data/build_dataset.py")
    df = pd.DataFrame()

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
df.head()

# ─── 2. Basic Info ───────────────────────────────────────────────
df.info()
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDate range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Road segments: {df['road_segment_id'].nunique()}")
print(f"Weather conditions: {df['weather_condition'].unique()}")

# ─── 3. Target Distribution ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(df["traffic_demand"], bins=80, edgecolor="black", alpha=0.7)
axes[0].set_xlabel("Traffic Demand (Vehicle Count)")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Distribution of Traffic Demand")
axes[1].boxplot(df["traffic_demand"])
axes[1].set_title("Boxplot of Traffic Demand")
plt.tight_layout()
plt.show()

print(f"Target stats:\n{df['traffic_demand'].describe()}")

# ─── 4. Time Series Plot ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
seg = df["road_segment_id"].iloc[0]
seg_df = df[df["road_segment_id"] == seg].set_index("timestamp")
ax.plot(seg_df.index, seg_df["traffic_demand"], linewidth=0.6, alpha=0.8)
ax.set_xlabel("Timestamp")
ax.set_ylabel("Traffic Demand")
ax.set_title(f"Traffic Demand Over Time - {seg}")
plt.tight_layout()
plt.show()

# ─── 5. Hourly Pattern ───────────────────────────────────────────
df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
df["is_weekend"] = pd.to_datetime(df["timestamp"]).dt.dayofweek >= 5

hourly_avg = df.groupby(["hour", "is_weekend"])["traffic_demand"].mean().unstack()
fig, ax = plt.subplots(figsize=(12, 5))
hourly_avg.plot(ax=ax, marker="o")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Avg Traffic Demand")
ax.set_title("Hourly Traffic Pattern: Weekday vs Weekend")
ax.legend(["Weekday", "Weekend"])
ax.set_xticks(range(24))
plt.tight_layout()
plt.show()

# ─── 6. Weather Impact ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df.boxplot(column="traffic_demand", by="weather_condition", ax=axes[0])
axes[0].set_title("Traffic Demand by Weather Condition")
axes[0].set_xlabel("Weather")

weather_corr = df[["temperature", "humidity", "rainfall", "visibility", "wind_speed", "traffic_demand"]].corr()
sns.heatmap(weather_corr, annot=True, cmap="coolwarm", center=0, ax=axes[1])
axes[1].set_title("Weather-Traffic Correlation")
plt.tight_layout()
plt.show()

# ─── 7. Road Type Analysis ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
df.boxplot(column="traffic_demand", by="road_type", ax=ax)
ax.set_title("Traffic Demand by Road Type")
ax.set_xlabel("Road Type")
plt.tight_layout()
plt.show()

# ─── 8. Correlation Heatmap ──────────────────────────────────────
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
ax.set_title("Full Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# ─── 9. Top Correlations with Target ─────────────────────────────
target_corr = corr["traffic_demand"].sort_values(ascending=False)
print("\nTop correlations with Traffic Demand:")
print(target_corr.head(15))
print("\nBottom correlations with Traffic Demand:")
print(target_corr.tail(10))

# ─── 10. Congestion Analysis ────────────────────────────────────
if "congestion_index" in df.columns:
    df["congestion_level"] = pd.cut(df["congestion_index"],
                                    bins=[0, 0.4, 0.6, 0.8, 1.0],
                                    labels=["Low", "Moderate", "High", "Severe"])
    fig, ax = plt.subplots(figsize=(8, 5))
    df["congestion_level"].value_counts().plot(kind="bar", ax=ax, color=["green", "gold", "orange", "red"])
    ax.set_title("Congestion Level Distribution")
    ax.set_xlabel("Level")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.show()

# ─── 11. Anomaly Detection ──────────────────────────────────────
Q1 = df["traffic_demand"].quantile(0.25)
Q3 = df["traffic_demand"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
anomalies = df[(df["traffic_demand"] < lower) | (df["traffic_demand"] > upper)]
print(f"\nAnomalies detected: {len(anomalies)} ({len(anomalies)/len(df)*100:.2f}%)")

# ─── 12. Summary ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("EDA SUMMARY")
print("=" * 60)
print(f"Dataset size: {len(df):,} records with {len(df.columns)} features")
print(f"Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
print(f"Traffic demand range: [{df['traffic_demand'].min():,}, {df['traffic_demand'].max():,}]")
print(f"Mean demand: {df['traffic_demand'].mean():.2f} ± {df['traffic_demand'].std():.2f}")
print(f"Peak hours: 7-9 AM (morning), 4-6 PM (evening)")
print(f"Top weather conditions: {df['weather_condition'].value_counts().head(3).to_dict()}")
print(f"Road segments: {df['road_segment_id'].nunique()}")
print(f"Missing data: {df.isnull().sum().sum()} total values")
print("=" * 60)

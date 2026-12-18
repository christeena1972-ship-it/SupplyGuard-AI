
# =====================================================
# SUPPLYGUARD AI
# M516 Business Project in Big Data & AI
# Student: Christeena Joy
# =====================================================

# Step 1: Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Step 2: Create output folders

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "outputs"
MODELS = BASE / "models"

OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# Step 3: Load the dataset

df = pd.read_csv(
    BASE / "data" / "DataCoSupplyChainDataset.csv",
    encoding="latin1"
)

df.columns = df.columns.str.strip()

# Step 4: Dataset overview

print("=" * 60)
print("SUPPLYGUARD AI - DATASET OVERVIEW")
print("=" * 60)

print("\nDataset loaded successfully!")

print("\nNumber of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nNumber of unique orders:")
print(df["Order Id"].nunique())

print("\nDataset columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nTarget variable distribution:")
print(df["Late_delivery_risk"].value_counts())

print("\nTarget distribution percentage:")
print(
    df["Late_delivery_risk"]
    .value_counts(normalize=True) * 100
)

# Step 5: Save data quality report

quality_report = pd.DataFrame({
    "Data_Type": df.dtypes.astype(str),
    "Missing_Values": df.isnull().sum(),
    "Missing_Percentage": df.isnull().mean() * 100
})

quality_report.to_csv(
    OUTPUT / "data_quality_report.csv"
)

# Step 6: Visualize target distribution

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Late_delivery_risk",
    hue="Late_delivery_risk",
    palette=["#2A9D8F", "#E76F51"],
    legend=False
)

plt.xticks(
    [0, 1],
    ["No Late Risk", "Late Risk"]
)

plt.title(
    "Distribution of Shipment Delay Risk",
    fontsize=15
)

plt.xlabel("Shipment Risk Status")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    OUTPUT / "target_distribution.png",
    dpi=300
)

plt.close()

print("\nData quality report saved.")
print("Target distribution chart saved.")
print("\nSTEP 1 COMPLETED SUCCESSFULLY!")


# =====================================================
# STAGE 2: DATA PREPROCESSING AND FEATURE ENGINEERING
# =====================================================

print("\n" + "=" * 60)
print("STAGE 2 - DATA PREPROCESSING")
print("=" * 60)

# Define target variable

target = "Late_delivery_risk"
date_column = "order date (DateOrders)"

# Select features available before shipment

categorical_features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Market",
    "Order Region",
    "Order Country",
    "Shipping Mode"
]

numeric_features = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate"
]

selected_columns = (
    ["Order Id", date_column, target]
    + categorical_features
    + numeric_features
)

# Create analytical dataset

clean_df = df[selected_columns].copy()

print("\nSelected columns:", len(selected_columns))

# Remove duplicate records

clean_df = clean_df.drop_duplicates(
    subset=None
) if df.duplicated().sum() > 0 else clean_df

# Convert order date into datetime format

clean_df[date_column] = pd.to_datetime(
    clean_df[date_column],
    errors="coerce"
)

# Remove records with missing essential values

clean_df = clean_df.dropna(
    subset=["Order Id", date_column, target]
)

# Ensure valid binary target values

clean_df = clean_df[
    clean_df[target].isin([0, 1])
].copy()

# Convert numerical columns

for column in numeric_features:

    clean_df[column] = pd.to_numeric(
        clean_df[column],
        errors="coerce"
    )

# =====================================================
# ORDER-LEVEL AGGREGATION
# =====================================================

print("\nPerforming order-level aggregation...")

clean_df = clean_df.sort_values(date_column)

aggregation = {
    date_column: "first",
    target: "max",
    "Days for shipment (scheduled)": "first",
    "Order Item Quantity": "sum",
    "Order Item Product Price": "mean",
    "Order Item Discount Rate": "mean"
}

for column in categorical_features:

    aggregation[column] = "first"

order_counts = clean_df.groupby(
    "Order Id"
).size()

orders = clean_df.groupby(
    "Order Id"
).agg(
    aggregation
).reset_index()

# Number of order lines

orders["Order_Line_Count"] = (
    orders["Order Id"].map(order_counts)
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================

orders["Order_Month"] = (
    orders[date_column].dt.month
)

orders["Order_DayOfWeek"] = (
    orders[date_column].dt.dayofweek
)

orders["Order_Hour"] = (
    orders[date_column].dt.hour
)

numeric_features += [
    "Order_Line_Count",
    "Order_Month",
    "Order_DayOfWeek",
    "Order_Hour"
]

features = (
    categorical_features
    + numeric_features
)

# Sort orders chronologically

orders = orders.sort_values(
    date_column
).reset_index(drop=True)

# Display preprocessing results

print("\nOriginal dataset shape:", df.shape)

print(
    "Order-level dataset shape:",
    orders.shape
)

print(
    "Number of predictive features:",
    len(features)
)

print("\nCategorical features:")
print(categorical_features)

print("\nNumerical features:")
print(numeric_features)

print("\nMissing values after preprocessing:")
print(orders.isnull().sum())

print("\nOrder-level target distribution:")
print(orders[target].value_counts())

print("\nOrder-level risk percentage:")
print(
    orders[target].value_counts(
        normalize=True
    ) * 100
)

print("\nEarliest order date:")
print(orders[date_column].min())

print("\nLatest order date:")
print(orders[date_column].max())

# Save processed data without personal identifiers

orders.drop(
    columns=["Order Id"]
).to_csv(
    OUTPUT / "processed_orders.csv",
    index=False
)

print("\nProcessed dataset saved successfully.")

# =====================================================
# STAGE 3: EXPLORATORY DATA ANALYSIS
# =====================================================

print("\n" + "=" * 60)
print("STAGE 3 - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Chart 1: Order-level target distribution

plt.figure(figsize=(8, 5))

sns.countplot(
    data=orders,
    x=target,
    hue=target,
    palette=["#2A9D8F", "#E76F51"],
    legend=False
)

plt.xticks(
    [0, 1],
    ["No Late Risk", "Late Risk"]
)

plt.title("Order-Level Shipment Risk Distribution")
plt.xlabel("Risk Status")
plt.ylabel("Number of Orders")
plt.tight_layout()

plt.savefig(
    OUTPUT / "01_order_risk_distribution.png",
    dpi=300
)

plt.close()

# Chart 2: Risk by shipping mode

shipping_risk = (
    orders.groupby("Shipping Mode")[target]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .reset_index()
)

shipping_risk.columns = [
    "Shipping Mode",
    "Risk Percentage"
]

print("\nRisk by shipping mode:")
print(shipping_risk.to_string(index=False))

shipping_risk.to_csv(
    OUTPUT / "shipping_risk.csv",
    index=False
)

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=shipping_risk,
    x="Shipping Mode",
    y="Risk Percentage",
    color="#287D8E"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.1f%%",
    padding=3
)

plt.ylim(0, 110)
plt.title("Shipment Risk by Shipping Mode")
plt.ylabel("Late Risk (%)")
plt.xlabel("Shipping Mode")
plt.tight_layout()

plt.savefig(
    OUTPUT / "02_shipping_mode_risk.png",
    dpi=300
)

plt.close()

# Chart 3: Risk by market

market_risk = (
    orders.groupby("Market")[target]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .reset_index()
)

market_risk.columns = [
    "Market",
    "Risk Percentage"
]

print("\nRisk by market:")
print(market_risk.to_string(index=False))

market_risk.to_csv(
    OUTPUT / "market_risk.csv",
    index=False
)

plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=market_risk,
    x="Market",
    y="Risk Percentage",
    color="#457B9D"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.1f%%",
    padding=3
)

plt.ylim(0, 110)
plt.title("Shipment Risk by Global Market")
plt.ylabel("Late Risk (%)")
plt.xlabel("Market")
plt.tight_layout()

plt.savefig(
    OUTPUT / "03_market_risk.png",
    dpi=300
)

plt.close()

# Chart 4: Monthly risk trend

monthly_risk = (
    orders.set_index(date_column)[target]
    .resample("MS")
    .mean()
    .mul(100)
)

monthly_risk.to_csv(
    OUTPUT / "monthly_risk.csv"
)

plt.figure(figsize=(12, 5))

plt.plot(
    monthly_risk.index,
    monthly_risk.values,
    color="#264653",
    marker="o",
    markersize=4
)

plt.title("Monthly Shipment Delay Risk Trend")
plt.xlabel("Order Date")
plt.ylabel("Late Risk (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT / "04_monthly_risk.png",
    dpi=300
)

plt.close()

# Chart 5: Correlation heatmap

correlation = orders[
    numeric_features + [target]
].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Numerical Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT / "05_correlation_heatmap.png",
    dpi=300
)

plt.close()

print("\nAll EDA charts saved successfully.")

print("\nSTAGE 2 AND STAGE 3 COMPLETED!")

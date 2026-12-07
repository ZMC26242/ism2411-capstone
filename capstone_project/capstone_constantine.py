"""
ISM2411 Capstone — Commercial Lending Analysis
Author: Zain Constantine
Date: December 6, 2026

Business Questions:
1. Which industries generate the greatest total profit?
2. How does borrower credit score relate to loan default rates?
3. Which regions generate the highest return relative to loan amounts?

AI Disclosure: ChatGPT assisted with project planning,
code development, data inspection, and debugging. 
All work was reviewed and modified by the author to ensure accuracy and relevance to the project objectives.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
# ── 1. LOAD ─────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())
# # ── 2. INSPECT ──────────────────────────────────
# Inspect categorical values for inconsistent formatting and typos.
print("\nIndustry categories:")
print(df["Industry"].value_counts())

print("\nLoan statuses:")
print(df["Loan Status"].value_counts())

print("\nRegions:")
print(df["Region"].value_counts())

# Identify duplicate records.
print("\nDuplicate records:")
print(df.duplicated().sum())

# Inspect the range of employee counts.
print("\nEmployee statistics:")
print(df["Employees"].describe())
# ── 3. CLEAN ────────────────────────────────────

# Standardize column names to make them easier to reference
# and maintain consistent naming throughout the analysis.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("\nStandardized column names:")
print(df.columns.tolist())
# Remove exact duplicate records to prevent double-counting
# loans and overstating financial performance.
df = df.drop_duplicates()

print("\nShape after removing duplicates:", df.shape)
# Convert inconsistent date formats into datetime values.
# Invalid dates become NaT (Not a Time).
# Retain these records because their financial data is still useful.
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

print("\nMissing or invalid application dates:")
print(df["application_date"].isnull().sum())
# Remove dollar signs and commas from loan amounts.
# Convert currency strings to numeric values for financial analysis.
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False)
df["loan_amount"] = pd.to_numeric(df["loan_amount"], errors="coerce")
# Remove currency formatting from profit values.
# Retain negative profits because they represent financial losses.
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False)
df["profit"] = pd.to_numeric(df["profit"], errors="coerce")

print("\nFinancial statistics:")
print(df[["loan_amount", "profit"]].describe())
# Remove unnecessary spaces and standardize capitalization
# to prevent the same industry from being counted separately.
df["industry"] = df["industry"].str.strip().str.title()

print("\nIndustry categories after formatting:")
print(df["industry"].value_counts())
# Correct remaining industry misspellings to ensure
# loans are grouped under their proper industry.
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print("\nCorrected industry categories:")
print(df["industry"].value_counts())
# Replace missing regions with "Unknown" to preserve
# financial records without assigning an incorrect region.
df["region"] = df["region"].fillna("Unknown")

# Retain missing credit scores to avoid introducing
# artificial values that could distort credit risk analysis.
# Exclude these records only from credit score analysis.
# Treat employee counts of 9999 as suspected placeholders.
# Replace them with missing values to preserve other loan data.
df.loc[df["employees"] == 9999, "employees"] = float("nan")
# Verify the results of all cleaning operations.
print("\nClean shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nRemaining duplicate records:")
print(df.duplicated().sum())

print("\nClean descriptive statistics:")
print(df.describe())

print("\nNumber of unique industries:")
print(df["industry"].nunique())
# ── 4. DERIVED COLUMNS ──────────────────────────

# Calculate profit as a percentage of the original loan amount.
# This allows profitability comparisons across different loan sizes.
df["profit_margin"] = (
    df["profit"] / df["loan_amount"].where(df["loan_amount"] > 0)
) * 100
# Create a binary indicator to calculate loan default rates.
# Defaulted loans receive 1; all other known statuses receive 0.
df["default_flag"] = (df["loan_status"] == "Default").astype(int)
# Group credit scores into standard credit rating ranges
# to compare default rates across borrower risk levels.
df["credit_category"] = pd.cut(
    df["credit_score"],
    bins=[300, 580, 670, 740, 800, 851],
    labels=["Poor", "Fair", "Good", "Very Good", "Exceptional"],
    right=False
)
# Verify that the derived financial metrics were created correctly.
print("\nDerived financial metrics:")
print(df[["profit_margin", "default_flag", "credit_category"]].head(10))

print("\nCredit category distribution:")
print(df["credit_category"].value_counts())

print("\nOverall observed default rate:")
print(f"{df['default_flag'].mean():.2%}")

print("\nUpdated dataset shape:")
print(df.shape)
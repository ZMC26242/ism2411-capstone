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
# ── 5. DESCRIPTIVE SUMMARY ──────────────────────

# Calculate overall financial performance across the loan portfolio.
total_loans = len(df)
total_loan_amount = df["loan_amount"].sum()
total_profit = df["profit"].sum()
average_loan = df["loan_amount"].mean()
average_profit = df["profit"].mean()

print("\nOverall financial performance:")
print(f"Total loans: {total_loans:,}")
print(f"Total loan amount: ${total_loan_amount:,.2f}")
print(f"Total profit: ${total_profit:,.2f}")
print(f"Average loan amount: ${average_loan:,.2f}")
print(f"Average profit per loan: ${average_profit:,.2f}")
# Summarize lending activity and profitability by industry.
industry_summary = df.groupby("industry").agg(
    total_loans=("loan_id", "count"),
    total_loan_amount=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
    average_profit=("profit", "mean")
)

print("\nFinancial performance by industry:")
print(industry_summary.round(2))
# ── 6. BUSINESS QUESTION 1 ──────────────────────

# Which industries generate the greatest total profit?

# Calculate and rank total profit by industry.
industry_profit = df.groupby("industry")["profit"].sum()
industry_profit = industry_profit.sort_values(ascending=False)

print("\nTotal profit by industry:")
print(industry_profit.round(2))

# Calculate industry profitability relative to lending volume.
# This provides a more meaningful comparison because
# the company's overall net profit is negative.
industry_return = (
    industry_summary["total_profit"] /
    industry_summary["total_loan_amount"]
) * 100

print("\nProfit relative to lending volume by industry (%):")
print(industry_return.sort_values(ascending=False).round(2))

# Create the charts directory if it does not already exist.
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

# Create a horizontal bar chart comparing industry profits.
plt.figure(figsize=(10, 6))

# Use green for profitable industries and red for losses.
sorted_profit = industry_profit.sort_values()

colors = [
    "seagreen" if value >= 0 else "firebrick"
    for value in sorted_profit
]

sorted_profit.plot(
    kind="barh",
    color=colors
)

# Add a reference line separating profits from losses.
plt.axvline(0, color="black", linewidth=0.8)

plt.title("Total Loan Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.ticklabel_format(style="plain", axis="x")
plt.tight_layout()

# Save the chart before displaying it.
plt.savefig(
    CHARTS_DIR / "industry_profit.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# Finding:
# Technology generated the highest total profit at $1.97 million,
# while Restaurants generated a loss of $4.61 million.
# Restaurant lending produced a loss of approximately 6.58%
# relative to lending volume, suggesting that the company
# should reassess its lending practices within this industry.
# ── 7. BUSINESS QUESTION 2 ──────────────────────

# How do borrower credit scores relate to loan default rates?

# Exclude loans with missing or uncategorized credit scores
# because they cannot be accurately assigned a risk category.
credit_data = df.dropna(subset=["credit_category"])

# Calculate loan counts, default counts, and default rates
# for each credit score category.
credit_summary = credit_data.groupby(
    "credit_category", observed=True
).agg(
    total_loans=("loan_id", "count"),
    total_defaults=("default_flag", "sum"),
    default_rate=("default_flag", "mean")
)

# Convert default rates into percentages.
credit_summary["default_rate"] *= 100

print("\nDefault rates by credit category:")
print(credit_summary.round(2))
# Create a bar chart comparing default rates across credit categories.
plt.figure(figsize=(10, 6))

colors = [
    "firebrick",
    "darkorange",
    "gold",
    "yellowgreen",
    "seagreen"
]

ax = credit_summary["default_rate"].plot(
    kind="bar",
    color=colors,
    rot=0
)

# Display the default rate above each bar.
ax.bar_label(ax.containers[0], fmt="%.2f%%", padding=3)

# Add the overall portfolio default rate as a reference line.
plt.axhline(
    df["default_flag"].mean() * 100,
    color="black",
    linestyle="--",
    label="Overall Default Rate"
)

plt.title("Loan Default Rates by Credit Score Category")
plt.xlabel("Credit Score Category")
plt.ylabel("Default Rate (%)")
plt.ylim(0, credit_summary["default_rate"].max() * 1.25)
plt.legend()
plt.tight_layout()

# Save the chart before displaying it.
plt.savefig(
    CHARTS_DIR / "credit_score_defaults.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()
# Finding:
# Borrowers with Poor credit had the highest observed default
# rate at 26.92%, compared to just 0.92% for Exceptional credit.
# Default rates consistently declined as credit scores increased.
# Poor and Fair credit borrowers accounted for 58.59% of defaults
# among loans with categorized credit scores.
# These findings suggest that the company should strengthen
# its risk assessment and risk-based pricing practices for
# borrowers with lower credit scores.
# ── 8. BUSINESS QUESTION 3 ──────────────────────

# Which geographic regions generate the highest return
# relative to loan amounts?

# Exclude unknown regions from geographic comparisons
# because these loans cannot be assigned to a specific region.
regional_data = df[df["region"] != "Unknown"]

# Calculate financial performance for each region.
regional_summary = regional_data.groupby("region").agg(
    total_loans=("loan_id", "count"),
    total_loan_amount=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
    average_profit=("profit", "mean"),
    default_rate=("default_flag", "mean")
)
# Calculate profit relative to total regional lending volume.
regional_summary["return_rate"] = (
    regional_summary["total_profit"] /
    regional_summary["total_loan_amount"]
) * 100

# Convert default rates to percentages.
regional_summary["default_rate"] *= 100

# Rank regions from highest to lowest return.
regional_summary = regional_summary.sort_values(
    "return_rate", ascending=False
)
print("\nRegional summary columns:")
print(regional_summary.columns.tolist())
print("\nRegional financial performance:")
print(regional_summary.round(2).to_string())
# Create a bar chart comparing regional returns.
plt.figure(figsize=(10, 6))

# Distinguish profitable regions from unprofitable regions.
colors = [
    "seagreen" if value >= 0 else "firebrick"
    for value in regional_summary["return_rate"]
]

ax = regional_summary["return_rate"].plot(
    kind="bar",
    color=colors,
    rot=0
)

# Display percentage values on each bar.
ax.bar_label(ax.containers[0], fmt="%.2f%%", padding=4)

# Add a reference line separating profits from losses.
plt.axhline(0, color="black", linewidth=0.8)

# Provide additional space for percentage labels.
ax.margins(y=0.20)

plt.title("Loan Profitability by Geographic Region")
plt.xlabel("Region")
plt.ylabel("Profit Relative to Lending Volume (%)")
plt.tight_layout()

# Save the chart before displaying it.
plt.savefig(
    CHARTS_DIR / "regional_returns.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()
# ── 9. SAVE CLEAN DATA ──────────────────────────

# Export the cleaned dataset with all derived financial metrics.
# Exclude the DataFrame index because it is not a business variable.
CLEAN_FILE = BASE_DIR / "data" / "clean_data.csv"

df.to_csv(CLEAN_FILE, index=False)

print("\nCapstone analysis complete.")
print(f"Clean data saved to: {CLEAN_FILE}")
print(f"Final dataset shape: {df.shape}")
print(f"Charts saved to: {CHARTS_DIR}")

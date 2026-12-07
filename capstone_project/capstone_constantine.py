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
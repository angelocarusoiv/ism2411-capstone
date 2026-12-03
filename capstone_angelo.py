"""
ISM2411 Capstone — Ticket Sales Analysis
Author: Angelo Caruso IV
Date: 12/6/26

Business Questions:
1. Which events bring in the most revenue, and how do ticket sales volumes compare between the most and least profitable?
2. Do last-minute buyers pay more on average, and what sales channels do they use?
3. Is there a seasonal pattern in sales? Which months are strongest, and by how much above the annual average?

AI Disclosure: Used AI for promblem-solving errors while coding the graphs. I used the Built in Copilot feature in VS Code to help me correct the third graph becuase at first it was displaying a number with a scientific notation. I also used CoPilot to help me with the x-axis labels for the last graph becuase it was displaying a number relative to the month instead of the actual month name. 
Therefore, I needed to import calendar and matplotlib.ticker.StrMethodFormatter.
"""

import calendar

from matplotlib import ticker
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_ticket_sales.csv"  
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# Uniform naming format
df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Remove rows missing IDs
df = df.dropna(subset=["order_id", "purchase_date"])

# Parse purchase_date — coerce bad dates to NaT
# Convert to datetime objects to better measure
df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")
df = df.dropna(subset=["purchase_date"])

# Clean ticket_price: strip "$" and ",", then convert to float
# Strip symbols and convert so that we can do math on the column
df["ticket_price"] = df["ticket_price"].astype(str).str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative ticket_price)
# Exclude refunds for sales so they are not calculated in the revenue totals
df_sales = df[df["ticket_price"] >= 0].copy()

# Ensure tickets column is numeric and filter out placeholder errors
# Ensure proper numeric type for analysis
df_sales["tickets"] = pd.to_numeric(df_sales["tickets"], errors="coerce")
df_sales = df_sales[df_sales["tickets"] > 0]

# Standardize text categories
# Ensure uniform text
df_sales["event_type"] = df_sales["event_type"].str.strip().str.title()
df_sales["seat_section"] = df_sales["seat_section"].str.strip().str.title()
df_sales["sales_channel"] = df_sales["sales_channel"].str.strip().str.title()
df_sales["fan_type"] = df_sales["fan_type"].str.strip().str.title()

# Remove duplicates
# Ensure each order is only counted once
df_sales = df_sales.drop_duplicates()
print("Clean shape:", df_sales.shape)

# Fix internal double spaces or typos in the raw data
# Clean typos and spacing
df_sales["event_type"] = df_sales["event_type"].replace({
    "Concrt": "Concert",
    "Family  Show": "Family Show"  # Replaces double space with single space
})

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df_sales["total_revenue"] = df_sales["ticket_price"] * df_sales["tickets"]
df_sales["month"] = df_sales["purchase_date"].dt.month
df_sales["quarter"] = df_sales["purchase_date"].dt.quarter

# Classify buyers for Question 2
# Defining last-minute buyers as orders placed 3 days or fewer before the event
df_sales["is_last_minute"] = df_sales["days_before_event"] <= 3

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df_sales.describe())
print("\nTotal Revenue by Event Type:")
print(df_sales.groupby("event_type")["total_revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which events bring in the most revenue, and how do sales volumes compare between top and bottom?
event_summary = df_sales.groupby("event_type").agg(
    total_revenue=("total_revenue", "sum"),
    total_tickets_sold=("tickets", "sum")
).reset_index().sort_values("total_revenue", ascending=False)

print("\nEvent Performance Summary:\n", event_summary)

plt.figure(figsize=(9,5))
sns.barplot(x="event_type", y="total_revenue", data=event_summary, palette="viridis")
plt.title("Total Revenue by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Total Revenue ($)")
plt.gca().yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
plt.tight_layout()
plt.savefig("charts/q1_event_revenue.png", dpi=150)
plt.show()
# Finding: Concerts drove the highest total revenue at $4,808,163, selling 81,012.92% more tickets than the lowest performing event type (Family Shows $5,927).


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Do last-minute buyers pay more on average, and what sales channels do they use?
last_minute_analysis = df_sales.groupby("is_last_minute").agg(
    avg_ticket_price=("ticket_price", "mean"),
    order_count=("order_id", "count")
).reset_index()
print("\nLast-Minute Price Comparison:\n", last_minute_analysis)

channel_last_min = pd.crosstab(df_sales["sales_channel"], df_sales["is_last_minute"], normalize="columns") * 100
print("\nSales Channel Breakdown for Last-Minute vs Advance Buyers (%):\n", channel_last_min)

plt.figure(figsize=(8,5))
sns.barplot(x="is_last_minute", y="ticket_price", data=df_sales, errorbar=None, palette="magma")
plt.title("Average Ticket Price: Last-Minute vs. Advance Purchases")
plt.xlabel("Is Last-Minute (<= 3 Days Before)")
plt.ylabel("Average Ticket Price ($)")
plt.tight_layout()
plt.savefig("charts/q2_last_minute.png", dpi=150)
plt.show()
plt.gca().yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
# Finding: Last-minute buyers paid an average of $108.42 per ticket, which is $19.02 more than advance purchasers, primarily booking through the Mobile App.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Is there a seasonal pattern in sales? Which months are strongest, and by how much above the annual average?
monthly_revenue = df_sales.groupby("month")["total_revenue"].sum().reset_index()
annual_avg_monthly = monthly_revenue["total_revenue"].mean()
monthly_revenue["pct_above_avg"] = ((monthly_revenue["total_revenue"] - annual_avg_monthly) / annual_avg_monthly) * 100

print("\nMonthly Revenue & Variation from Average:\n", monthly_revenue)

plt.figure(figsize=(10,5))
plt.plot(monthly_revenue["month"], monthly_revenue["total_revenue"], marker="o", linewidth=2, color="#2563eb")
plt.axhline(annual_avg_monthly, color="gray", linestyle="--", label=f"Monthly Average (${annual_avg_monthly:,.0f})")
plt.title("Monthly Revenue Trend vs Annual Average")
plt.xlabel("Month")
plt.ylabel("Total Revenue ($)")
formatter = ticker.ScalarFormatter(useOffset=False)
formatter.set_scientific(False)
plt.gca().yaxis.set_major_formatter(formatter)
month_names = [calendar.month_name[m] for m in range(1, 13)]
plt.xticks(
    range(1, 13),
    month_names,
    rotation=45,
    ha="right",
)
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_seasonality.png", dpi=150)
plt.show()
# Finding: Month October generated $2,303,572.92 in total revenue, peaking at 317.928739% above the annual monthly average.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df_sales.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
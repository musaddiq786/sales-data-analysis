"""Create data/sales_data.csv: a SYNTHETIC sample dataset for testing.

None of these records are real. Orders, prices and cities are randomly
generated (fixed seed, so the output is reproducible). A few rows are
deliberately damaged (duplicates, missing values, bad dates, negative
quantities) so the cleaning step has something to do.

Usage:  python generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
NUM_ORDERS = 1200
OUTPUT_FILE = Path(__file__).parent / "data" / "sales_data.csv"

# Product -> fixed unit price. Weights control how often a product is picked.
PRODUCTS = {
    "Laptop": (55000, 0.06),
    "Smartphone": (22000, 0.12),
    "Tablet": (18000, 0.08),
    "Headphones": (2500, 0.18),
    "Smart Watch": (6500, 0.10),
    "Keyboard": (1200, 0.14),
    "Mouse": (700, 0.16),
    "Monitor": (11000, 0.07),
    "Webcam": (3000, 0.05),
    "Power Bank": (1500, 0.04),
}

# City -> weight (share of orders).
CITIES = {
    "Mumbai": 0.28,
    "Delhi": 0.24,
    "Bengaluru": 0.22,
    "Hyderabad": 0.14,
    "Pune": 0.12,
}

# Relative order volume per month (Jan..Dec): mild growth and a festive peak.
MONTH_WEIGHTS = [0.8, 0.8, 0.9, 0.9, 1.0, 1.0, 1.0, 1.1, 1.1, 1.3, 1.5, 1.4]


def build_clean_rows(rng):
    """Generate order lines for the year 2025."""
    months = rng.choice(12, size=NUM_ORDERS, p=np.array(MONTH_WEIGHTS) / sum(MONTH_WEIGHTS)) + 1
    names = list(PRODUCTS)
    product_p = np.array([PRODUCTS[n][1] for n in names])
    product_p = product_p / product_p.sum()
    city_names = list(CITIES)
    city_p = np.array(list(CITIES.values()))

    rows = []
    for number, month in enumerate(months, start=1):
        days_in_month = pd.Period(f"2025-{month:02d}").days_in_month
        date = pd.Timestamp(2025, int(month), int(rng.integers(1, days_in_month + 1)))
        city = rng.choice(city_names, p=city_p)
        # One order has 1 to 3 different products.
        line_count = int(rng.choice([1, 2, 3], p=[0.7, 0.2, 0.1]))
        for product in rng.choice(names, size=line_count, replace=False, p=product_p):
            rows.append({
                "Order ID": f"ORD-{number:05d}",
                "Order Date": date.strftime("%Y-%m-%d"),
                "Product": product,
                "Quantity": int(rng.integers(1, 5)),
                "Unit Price": PRODUCTS[product][0],
                "City": city,
            })
    return pd.DataFrame(rows)


def add_defects(df, rng):
    """Damage a few rows on purpose so the cleaning code can be tested."""
    df = df.copy()
    df["Unit Price"] = df["Unit Price"].astype(object)  # allows a text value in this column
    picks = rng.choice(len(df), size=40, replace=False)

    df.loc[picks[0:8], "City"] = np.nan                       # missing city
    df.loc[picks[8:14], "Quantity"] = np.nan                  # missing quantity
    df.loc[picks[14:20], "Order Date"] = ["2025-02-30", "not available", "31/13/2025",
                                          "", "2025-00-10", "yesterday"]   # invalid dates
    df.loc[picks[20:24], "Quantity"] = -1                     # negative quantity
    df.loc[picks[24:27], "Unit Price"] = "abc"                # wrong data type
    df.loc[picks[27:30], "Product"] = df.loc[picks[27:30], "Product"].str.upper()  # inconsistent capitalisation

    duplicates = df.sample(n=15, random_state=SEED)           # exact duplicate rows
    return pd.concat([df, duplicates], ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    df = add_defects(build_clean_rows(rng), rng)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {len(df)} synthetic rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

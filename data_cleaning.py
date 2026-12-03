"""Loading, validating and cleaning the sales data.

This module only prepares data. It does not calculate any business results.
"""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Order ID", "Order Date", "Product", "Quantity", "Unit Price", "City"]

# Lets headers like "order_id" or "UNIT PRICE" match the expected names.
_COLUMN_LOOKUP = {"".join(ch for ch in c.lower() if ch.isalnum()): c for c in REQUIRED_COLUMNS}


def _standardise_columns(df):
    """Rename columns to the expected names, ignoring case, spaces and underscores."""
    renamed = {}
    for col in df.columns:
        key = "".join(ch for ch in str(col).lower() if ch.isalnum())
        if key in _COLUMN_LOOKUP:
            renamed[col] = _COLUMN_LOOKUP[key]
    return df.rename(columns=renamed)


def load_csv_files(paths):
    """Read one or more CSV files and combine them into a single DataFrame.

    Files that are missing, empty, unreadable or lack required columns are
    skipped with a warning. Raises ValueError if nothing could be loaded.
    """
    frames = []
    for path in paths:
        try:
            # Read everything as text first; types are fixed in clean_data().
            df = pd.read_csv(path, dtype=str)
        except FileNotFoundError:
            print(f"  Warning: file not found, skipped: {path}")
            continue
        except pd.errors.EmptyDataError:
            print(f"  Warning: file is empty, skipped: {path}")
            continue
        except (pd.errors.ParserError, UnicodeDecodeError, OSError) as error:
            print(f"  Warning: could not read {path} ({error}), skipped")
            continue

        df = _standardise_columns(df)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            print(f"  Warning: {path} is missing columns {missing}, skipped")
            continue

        print(f"  Loaded {len(df):,} rows from {path}")
        frames.append(df[REQUIRED_COLUMNS])

    if not frames:
        raise ValueError("No usable CSV data was loaded.")
    return pd.concat(frames, ignore_index=True)


def clean_data(df):
    """Clean the combined data and add Revenue and Month columns.

    Returns (clean_df, stats). `stats` counts what was changed or removed.
    """
    stats = {"rows_loaded": len(df)}
    df = df.copy()

    # 1. Trim whitespace and treat blank text as missing.
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].str.strip().replace("", np.nan)
    stats["missing_values"] = df.isna().sum().astype(int).to_dict()

    # 2. A missing city does not stop us calculating revenue, so keep the row.
    stats["city_filled_unknown"] = int(df["City"].isna().sum())
    df["City"] = df["City"].fillna("Unknown").str.title()

    # 3. Other columns are essential. Drop rows where any of them is missing.
    essential = ["Order ID", "Order Date", "Product", "Quantity", "Unit Price"]
    before = len(df)
    df = df.dropna(subset=essential)
    stats["dropped_missing_values"] = before - len(df)

    # 4. Convert dates. Anything that is not a real date becomes NaT and is dropped.
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce", format="mixed")
    before = len(df)
    df = df.dropna(subset=["Order Date"])
    stats["dropped_invalid_dates"] = before - len(df)

    # 5. Convert numbers. Text, zero, negative, infinite or fractional quantities are invalid.
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Unit Price"] = pd.to_numeric(df["Unit Price"], errors="coerce")
    valid = (
        np.isfinite(df["Quantity"]) & np.isfinite(df["Unit Price"])
        & (df["Quantity"] > 0) & (df["Unit Price"] > 0)
        & (df["Quantity"] == df["Quantity"].round())
    )
    stats["dropped_invalid_numbers"] = int((~valid).sum())
    df = df[valid].copy()
    df["Quantity"] = df["Quantity"].astype(int)
    df["Unit Price"] = df["Unit Price"].astype(float)

    # 6. Make product spelling consistent ("laptop" and "Laptop" are one product).
    df["Product"] = df["Product"].str.split().str.join(" ")
    most_common_spelling = df.groupby(df["Product"].str.lower())["Product"].agg(
        lambda names: names.value_counts().idxmax()
    )
    df["Product"] = df["Product"].str.lower().map(most_common_spelling)

    # 7. Remove exact duplicate rows (e.g. the same file loaded twice).
    before = len(df)
    df = df.drop_duplicates()
    stats["duplicates_removed"] = before - len(df)

    # 8. Derived columns.
    df["Revenue"] = df["Quantity"] * df["Unit Price"]
    df["Month"] = df["Order Date"].dt.to_period("M")
    df = df.sort_values(["Order Date", "Order ID"]).reset_index(drop=True)

    stats["rows_after_cleaning"] = len(df)
    return df, stats


def print_cleaning_summary(stats):
    """Print the cleaning statistics."""
    print(f"  Rows loaded                    : {stats['rows_loaded']:,}")
    print(f"  Missing values found           : "
          + (", ".join(f"{k}={v}" for k, v in stats["missing_values"].items() if v) or "none"))
    print(f"  Missing city set to 'Unknown'  : {stats['city_filled_unknown']:,}")
    print(f"  Dropped (missing key values)   : {stats['dropped_missing_values']:,}")
    print(f"  Dropped (invalid dates)        : {stats['dropped_invalid_dates']:,}")
    print(f"  Dropped (invalid qty or price) : {stats['dropped_invalid_numbers']:,}")
    print(f"  Duplicate rows removed         : {stats['duplicates_removed']:,}")
    print(f"  Rows after cleaning            : {stats['rows_after_cleaning']:,}")

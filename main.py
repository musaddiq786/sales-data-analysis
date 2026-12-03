"""Sales Data Analysis: runs the full pipeline.

Usage:
    python main.py                       # uses data/sales_data.csv
    python main.py a.csv b.csv           # combine several files
    python main.py path/to/folder        # combine every .csv in a folder
    python main.py --output-dir results  # write outputs somewhere else
"""

import argparse
import sys
from pathlib import Path

import data_cleaning
import sales_analysis
import visualization

BASE_DIR = Path(__file__).parent
DEFAULT_INPUT = BASE_DIR / "data" / "sales_data.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Analyse sales data from one or more CSV files.")
    parser.add_argument("inputs", nargs="*", default=[str(DEFAULT_INPUT)],
                        help="CSV files and/or folders containing CSV files")
    parser.add_argument("--output-dir", default=str(BASE_DIR / "outputs"),
                        help="folder for charts/ and reports/ (default: outputs)")
    return parser.parse_args()


def collect_csv_paths(inputs):
    """Turn the command-line inputs into a list of CSV file paths."""
    paths = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            found = sorted(path.glob("*.csv"))
            if not found:
                print(f"  Warning: no .csv files in folder {path}")
            paths.extend(found)
        else:
            paths.append(path)
    return paths


def heading(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def show_dataset_info(df):
    print(f"  Rows            : {len(df):,}")
    print(f"  Unique orders   : {df['Order ID'].nunique():,}")
    print(f"  Date range      : {df['Order Date'].min():%Y-%m-%d} to {df['Order Date'].max():%Y-%m-%d}")
    print(f"  Products        : {df['Product'].nunique()}")
    print(f"  Cities          : {df.loc[df['City'] != 'Unknown', 'City'].nunique()} "
          f"(plus 'Unknown' if the city was missing)")
    print(f"  Total revenue   : {df['Revenue'].sum():,.2f}")
    print("  Column types:")
    for column in ["Order ID", "Order Date", "Product", "Quantity", "Unit Price", "City", "Revenue"]:
        print(f"    {column:<12} {df[column].dtype}")


def show_table(table, **kwargs):
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}", **kwargs))


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    charts_dir = output_dir / "charts"
    reports_dir = output_dir / "reports"

    try:
        heading("1. LOADING DATA")
        raw = data_cleaning.load_csv_files(collect_csv_paths(args.inputs))

        heading("2. CLEANING")
        df, stats = data_cleaning.clean_data(raw)
        data_cleaning.print_cleaning_summary(stats)
        if df.empty:
            print("\nNo valid rows left after cleaning. Nothing to analyse.")
            sys.exit(1)

        heading("3. DATASET INFORMATION")
        show_dataset_info(df)

        monthly = sales_analysis.monthly_revenue(df)
        products = sales_analysis.product_performance(df)
        cities = sales_analysis.city_performance(df)

        heading("4. MONTHLY SALES")
        show_table(monthly)
        best = monthly.loc[monthly["Revenue"].idxmax()]
        worst = monthly.loc[monthly["Revenue"].idxmin()]
        print(f"\n  Highest month: {best['Month']} ({best['Revenue']:,.2f})")
        print(f"  Lowest month : {worst['Month']} ({worst['Revenue']:,.2f})")

        heading("5. PRODUCT PERFORMANCE")
        show_table(products)
        by_quantity = products.sort_values("Quantity", ascending=False).head(5)
        print("\n  Top 5 by quantity sold:")
        print("    " + ", ".join(f"{r.Product} ({r.Quantity:,})" for r in by_quantity.itertuples()))

        heading("6. CITY-WISE REVENUE")
        show_table(cities)

        heading("7. BUSINESS INSIGHTS")
        insights = sales_analysis.generate_insights(df, monthly, products, cities)
        for line in insights:
            print(f"  - {line}")

        heading("8. SAVING CHARTS AND REPORTS")
        chart_paths = [
            visualization.plot_monthly_revenue(monthly, charts_dir),
            visualization.plot_top_products(products, charts_dir),
            visualization.plot_city_sales(cities, charts_dir),
            visualization.plot_product_pie(products, charts_dir),
        ]
        reports_dir.mkdir(parents=True, exist_ok=True)
        monthly.to_csv(reports_dir / "monthly_revenue.csv", index=False)
        products.to_csv(reports_dir / "product_performance.csv", index=False)
        cities.to_csv(reports_dir / "city_performance.csv", index=False)
        df.assign(Month=df["Month"].astype(str)).to_csv(reports_dir / "cleaned_sales_data.csv", index=False)
        (reports_dir / "business_insights.txt").write_text("\n".join(f"- {i}" for i in insights) + "\n",
                                                           encoding="utf-8")
        for path in chart_paths:
            print(f"  Chart : {path}")
        print(f"  Reports saved in: {reports_dir}")

    except (ValueError, OSError) as error:
        print(f"\nError: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

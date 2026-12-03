"""Sales calculations and automatic insights.

Every function takes the cleaned DataFrame from data_cleaning.clean_data()
and returns a DataFrame or a list of text lines. Nothing is printed or plotted here.
"""

import numpy as np
import pandas as pd


def monthly_revenue(df):
    """Total revenue per month, including months with no sales (revenue 0)."""
    totals = df.groupby("Month")["Revenue"].sum()
    all_months = pd.period_range(totals.index.min(), totals.index.max(), freq="M")
    totals = totals.reindex(all_months, fill_value=0.0)

    result = pd.DataFrame({"Month": all_months.astype(str), "Revenue": totals.to_numpy()})
    previous = result["Revenue"].shift(1)
    # Growth is undefined when the previous month had no revenue (avoids dividing by zero).
    safe_previous = previous.where(previous > 0, np.nan)
    result["MoM Growth %"] = ((result["Revenue"] - previous) / safe_previous * 100).round(1)
    return result


def product_performance(df):
    """Quantity sold, revenue and revenue share for each product, highest revenue first."""
    result = df.groupby("Product").agg(
        Quantity=("Quantity", "sum"),
        Revenue=("Revenue", "sum"),
    ).reset_index()
    total = result["Revenue"].sum()
    result["Revenue Share %"] = (result["Revenue"] / total * 100).round(2) if total > 0 else 0.0
    return result.sort_values("Revenue", ascending=False).reset_index(drop=True)


def city_performance(df):
    """Revenue, order count and average order value for each city."""
    result = df.groupby("City").agg(
        Revenue=("Revenue", "sum"),
        Orders=("Order ID", "nunique"),
    ).reset_index()
    result["Avg Order Value"] = (result["Revenue"] / result["Orders"].replace(0, np.nan)).round(2)
    total = result["Revenue"].sum()
    result["Revenue Share %"] = (result["Revenue"] / total * 100).round(2) if total > 0 else 0.0
    return result.sort_values("Revenue", ascending=False).reset_index(drop=True)


def _partial_month_notes(df):
    """Warn if the first or last month in the data is not a full month."""
    first, last = df["Order Date"].min(), df["Order Date"].max()
    notes = []
    if first.day > 1:
        notes.append(f"{first:%B %Y}")
    if last != last + pd.offsets.MonthEnd(0):
        notes.append(f"{last:%B %Y}")
    return notes


def _trend_sentence(monthly, partial_months):
    """Describe the overall direction using a straight-line fit through monthly revenue."""
    complete = monthly[~monthly["Month"].isin(
        [pd.Period(m, "M").strftime("%Y-%m") for m in partial_months]
    )]
    if len(complete) < 3:
        return None
    x = np.arange(len(complete))
    slope = np.polyfit(x, complete["Revenue"].to_numpy(), 1)[0]
    mean = complete["Revenue"].mean()
    change_pct = slope / mean * 100 if mean > 0 else 0.0
    if abs(change_pct) < 1:
        direction = "roughly flat"
    elif change_pct > 0:
        direction = f"rising by about {change_pct:.1f}% of the average month per month"
    else:
        direction = f"falling by about {abs(change_pct):.1f}% of the average month per month"
    return (f"Trend across {len(complete)} complete months: revenue is {direction} "
            f"(straight-line fit).")


def generate_insights(df, monthly, products, cities):
    """Build plain-English insights. Every number comes from the data passed in."""
    insights = []
    total_revenue = df["Revenue"].sum()
    orders = df["Order ID"].nunique()
    first, last = df["Order Date"].min(), df["Order Date"].max()

    insights.append(
        f"The data covers {first:%d %b %Y} to {last:%d %b %Y}: {orders:,} orders, "
        f"total revenue {total_revenue:,.2f}, average order value {total_revenue / orders:,.2f}."
    )

    # Months
    best = monthly.loc[monthly["Revenue"].idxmax()]
    worst = monthly.loc[monthly["Revenue"].idxmin()]
    if len(monthly) > 1:
        insights.append(f"Highest-revenue month: {best['Month']} ({best['Revenue']:,.2f}).")
        insights.append(f"Lowest-revenue month: {worst['Month']} ({worst['Revenue']:,.2f}).")
        if worst["Revenue"] > 0:
            insights.append(f"The best month earned {best['Revenue'] / worst['Revenue']:.1f}x "
                            f"the revenue of the weakest month.")
        growth = monthly["MoM Growth %"].dropna()
        if not growth.empty:
            jump = monthly.loc[growth.idxmax()]
            drop = monthly.loc[growth.idxmin()]
            insights.append(f"Largest month-on-month rise: {jump['Month']} ({jump['MoM Growth %']:+.1f}%). "
                            f"Largest fall: {drop['Month']} ({drop['MoM Growth %']:+.1f}%).")
    partial = _partial_month_notes(df)
    if partial:
        insights.append(f"Caution: {' and '.join(partial)} only partly covered by the data, "
                        f"so its monthly total is not comparable with full months.")
    trend = _trend_sentence(monthly, partial)
    if trend:
        insights.append(trend)

    # Products
    top_rev = products.iloc[0]
    top_qty = products.sort_values("Quantity", ascending=False).iloc[0]
    insights.append(f"Top product by revenue: {top_rev['Product']} "
                    f"({top_rev['Revenue']:,.2f}, {top_rev['Revenue Share %']:.1f}% of revenue).")
    if top_qty["Product"] == top_rev["Product"]:
        insights.append(f"{top_qty['Product']} also sells the most units ({int(top_qty['Quantity']):,}).")
    else:
        insights.append(f"{top_qty['Product']} sells the most units ({int(top_qty['Quantity']):,}) "
                        f"but {top_rev['Product']} earns more revenue.")
    if len(products) > 3:
        share = products["Revenue Share %"].head(3).sum()
        names = ", ".join(products["Product"].head(3))
        insights.append(f"The top 3 products ({names}) make up {share:.1f}% of total revenue.")

    # Cities. "Unknown" (city not recorded) is not a real city, so it is left out of rankings.
    known = cities[cities["City"] != "Unknown"]
    if len(known) > 1:
        top_city, low_city = known.iloc[0], known.iloc[-1]
        insights.append(f"Best-performing city: {top_city['City']} "
                        f"({top_city['Revenue']:,.2f}, {top_city['Revenue Share %']:.1f}% of revenue).")
        insights.append(f"Lowest-performing city: {low_city['City']} "
                        f"({low_city['Revenue']:,.2f}, {low_city['Revenue Share %']:.1f}%).")
        best_aov = known.loc[known["Avg Order Value"].idxmax()]
        insights.append(f"Highest average order value: {best_aov['City']} ({best_aov['Avg Order Value']:,.2f}).")
    elif len(known) == 1:
        insights.append(f"All recorded sales come from one city: {known.iloc[0]['City']}.")

    unknown = cities[cities["City"] == "Unknown"]
    if not unknown.empty:
        insights.append(f"{unknown.iloc[0]['Revenue Share %']:.1f}% of revenue has no city recorded "
                        f"and is excluded from the city rankings.")
    return insights

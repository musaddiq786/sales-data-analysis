"""Matplotlib charts. Each function saves one PNG and returns its path."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so it works without a display (e.g. Colab, servers)
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COLOR = "#2E6F9E"
_thousands = FuncFormatter(lambda value, _: f"{value:,.0f}")


def _save(fig, folder, filename):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_monthly_revenue(monthly, folder):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["Month"], monthly["Revenue"], marker="o", color=COLOR, linewidth=2)
    best = monthly["Revenue"].idxmax()
    ax.annotate(f"Peak: {monthly.loc[best, 'Revenue']:,.0f}",
                (monthly.loc[best, "Month"], monthly.loc[best, "Revenue"]),
                textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax.set_title("Monthly Revenue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.yaxis.set_major_formatter(_thousands)
    ax.set_ylim(0, monthly["Revenue"].max() * 1.12)
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, folder, "monthly_revenue.png")


def plot_top_products(products, folder, top_n=10):
    top = products.head(top_n).iloc[::-1]  # reversed so the largest bar is at the top
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top["Product"], top["Revenue"], color=COLOR)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in top["Revenue"]], padding=3, fontsize=9)
    ax.set_title(f"Top {len(top)} Products by Revenue")
    ax.set_xlabel("Revenue")
    ax.xaxis.set_major_formatter(_thousands)
    ax.set_xlim(right=top["Revenue"].max() * 1.15)
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, folder, "top_products.png")


def plot_city_sales(cities, folder):
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(cities["City"], cities["Revenue"], color=COLOR)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in cities["Revenue"]], padding=3, fontsize=9)
    ax.set_title("Revenue by City")
    ax.set_xlabel("City")
    ax.set_ylabel("Revenue")
    ax.yaxis.set_major_formatter(_thousands)
    ax.set_ylim(top=cities["Revenue"].max() * 1.12)
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, folder, "city_revenue.png")


def plot_product_pie(products, folder, top_n=6):
    """Pie of the top products; the remaining products are grouped as 'Other'."""
    top = products.head(top_n)
    labels = list(top["Product"])
    values = list(top["Revenue"])
    other = products["Revenue"].iloc[top_n:].sum()
    if other > 0:
        labels.append("Other")
        values.append(other)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90, counterclock=False,
           pctdistance=0.8, wedgeprops={"edgecolor": "white"})
    ax.set_title("Revenue Distribution by Product")
    return _save(fig, folder, "product_revenue_share.png")

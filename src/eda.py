"""
eda.py

Exploratory data analysis for the delivery delay dataset. Generates and
saves every plot referenced in notebooks/01_EDA.ipynb to
reports/eda_plots/. Kept as a plain module (not just notebook cells) so
the same analysis can be re-run headlessly or imported elsewhere.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")

PLOTS_DIR = Path(__file__).resolve().parents[1] / "reports" / "eda_plots"


def class_distribution(df: pd.DataFrame) -> pd.Series:
    """Return and plot the % of orders that are late vs on-time."""
    dist = df["is_late"].value_counts(normalize=True).rename({0: "On Time", 1: "Late"})
    fig, ax = plt.subplots(figsize=(5, 4))
    dist.plot(kind="bar", ax=ax, color=["#2e7d32", "#c62828"])
    ax.set_title("Class Distribution: Late vs On-Time Deliveries")
    ax.set_ylabel("Proportion of Orders")
    for i, v in enumerate(dist.values):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_class_distribution.png", dpi=120)
    plt.close(fig)
    return dist


def delay_rate_by_category(df: pd.DataFrame, top_n: int = 15) -> pd.Series:
    """Plot delay rate by product category, top N categories by order volume."""
    counts = df["primary_product_category"].value_counts().head(top_n).index
    subset = df[df["primary_product_category"].isin(counts)]
    rates = subset.groupby("primary_product_category")["is_late"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    rates.plot(kind="barh", ax=ax, color="#c62828")
    ax.set_title(f"Delay Rate by Product Category (top {top_n} by volume)")
    ax.set_xlabel("Delay Rate")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_delay_rate_by_category.png", dpi=120)
    plt.close(fig)
    return rates


def top_delaying_sellers(df: pd.DataFrame, min_orders: int = 20, top_n: int = 15) -> pd.Series:
    """Plot the sellers with the highest delay rate, among sellers with a minimum order count."""
    seller_stats = df.groupby("primary_seller_id").agg(
        delay_rate=("is_late", "mean"), n_orders=("order_id", "count")
    )
    seller_stats = seller_stats[seller_stats["n_orders"] >= min_orders]
    top = seller_stats.sort_values("delay_rate", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(top)), top["delay_rate"], color="#ef6c00")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"seller_{i[:8]}" for i in top.index])
    ax.set_title(f"Top {top_n} Sellers by Delay Rate (min {min_orders} orders)")
    ax.set_xlabel("Delay Rate")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_top_delaying_sellers.png", dpi=120)
    plt.close(fig)
    return top


def order_value_vs_delay(df: pd.DataFrame):
    """Plot distribution of order value (total_price) split by delay outcome."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, name, color in [(0, "On Time", "#2e7d32"), (1, "Late", "#c62828")]:
        subset = df.loc[df["is_late"] == label, "total_price"].clip(upper=500)
        sns.kdeplot(subset, ax=ax, label=name, fill=True, alpha=0.3, color=color)
    ax.set_title("Order Value Distribution by Delivery Outcome")
    ax.set_xlabel("Order Value (R$, clipped at 500)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_order_value_vs_delay.png", dpi=120)
    plt.close(fig)


def state_mismatch_vs_delay(df: pd.DataFrame):
    """Plot delay rate when customer and seller are in the same state vs different states."""
    df = df.copy()
    df["same_state"] = (df["customer_state"] == df["primary_seller_state"])
    rates = df.groupby("same_state")["is_late"].mean().rename({True: "Same State", False: "Different State"})

    fig, ax = plt.subplots(figsize=(5, 4))
    rates.plot(kind="bar", ax=ax, color=["#1565c0", "#c62828"])
    ax.set_title("Delay Rate: Same State vs Different State (Seller/Customer)")
    ax.set_ylabel("Delay Rate")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 0.002, f"{v:.1%}", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_state_match_vs_delay.png", dpi=120)
    plt.close(fig)
    return rates


def correlation_heatmap(df: pd.DataFrame):
    """Plot a correlation heatmap of numeric features against the target."""
    numeric_cols = [
        "is_late", "items_count", "total_price", "total_freight_value",
        "avg_product_weight_g", "payment_installments", "payment_value",
        "seller_delay_rate", "seller_order_volume",
    ]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_correlation_heatmap.png", dpi=120)
    plt.close(fig)
    return corr


def run_all(df: pd.DataFrame):
    """Run every EDA plot function and save all outputs to reports/eda_plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "class_distribution": class_distribution(df),
        "delay_rate_by_category": delay_rate_by_category(df),
        "top_delaying_sellers": top_delaying_sellers(df),
        "state_mismatch_vs_delay": state_mismatch_vs_delay(df),
    }
    order_value_vs_delay(df)
    correlation_heatmap(df)
    print(f"Saved {len(list(PLOTS_DIR.glob('*.png')))} EDA plots to {PLOTS_DIR}")
    return results


if __name__ == "__main__":
    from data_loader import build_master_dataframe

    master = build_master_dataframe()
    run_all(master)

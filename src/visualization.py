import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from .utils import OUTPUTS_DIR


class Visualizer:
    """EDA plots for the daily sales data (Task 3)."""

    def __init__(self, output_dir=None):
        self.output_dir = Path(output_dir) if output_dir else OUTPUTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_timeline(self, sales_df: pd.DataFrame, save=True):
        """Revenue and COGS over the full training period."""
        fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        axes[0].plot(sales_df["Date"], sales_df["Revenue"] / 1e6, lw=0.5)
        axes[0].set_ylabel("Revenue (M)")
        axes[0].set_title("Revenue 2012–2022")
        axes[1].plot(sales_df["Date"], sales_df["COGS"] / 1e6, lw=0.5, color="red")
        axes[1].set_ylabel("COGS (M)")
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "eda_timeline.png", dpi=120)
        plt.show()

    def plot_seasonality(self, sales_df: pd.DataFrame, save=True):
        """Mean daily revenue by month, one line per year."""
        df = sales_df.copy()
        df["Y"] = df["Date"].dt.year
        df["M"] = df["Date"].dt.month
        monthly = df.groupby(["Y", "M"])["Revenue"].mean().reset_index()

        fig, ax = plt.subplots(figsize=(12, 5))
        for y in sorted(df["Y"].unique()):
            d = monthly[monthly["Y"] == y]
            ax.plot(d["M"], d["Revenue"] / 1e6, marker="o", label=str(y))
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Month")
        ax.set_ylabel("Avg daily Revenue (M)")
        ax.set_title("Monthly Seasonality by Year")
        ax.legend(ncol=4, fontsize=8)
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "eda_monthly.png", dpi=120)
        plt.show()

    def plot_quarterly_margin(self, sales_df: pd.DataFrame, save=True):
        """COGS/Revenue ratio by quarter — highlights Q3 odd/even year pattern."""
        df = sales_df.copy()
        df["Y"] = df["Date"].dt.year
        df["Q"] = df["Date"].dt.quarter
        q_margin = (
            df.groupby(["Y", "Q"])
            .apply(lambda x: x["COGS"].sum() / x["Revenue"].sum(), include_groups=False)
            .reset_index(name="margin")
        )

        fig, ax = plt.subplots(figsize=(11, 4))
        for q in [1, 2, 3, 4]:
            d = q_margin[q_margin["Q"] == q]
            ax.plot(d["Y"], d["margin"], marker="o", label=f"Q{q}")
        ax.axhline(0.9, color="gray", ls="--", lw=0.8)
        ax.set_title("COGS/Revenue Ratio by Quarter")
        ax.set_xlabel("Year")
        ax.set_ylabel("Margin ratio")
        ax.legend()
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "eda_margin.png", dpi=120)
        plt.show()

    def plot_forecast(self, submission_df: pd.DataFrame, sales_df: pd.DataFrame = None, save=True):
        """Plot forecast vs historical (if provided)."""
        sub = submission_df.copy()
        sub["Date"] = pd.to_datetime(sub["Date"])

        fig, ax = plt.subplots(figsize=(13, 5))
        if sales_df is not None:
            ax.plot(sales_df["Date"], sales_df["Revenue"] / 1e6, lw=0.5, label="Historical")
        ax.plot(sub["Date"], sub["Revenue"] / 1e6, lw=1.2, color="orange", label="Forecast")
        ax.set_ylabel("Revenue (M)")
        ax.set_title("Revenue Forecast")
        ax.legend()
        plt.tight_layout()
        if save:
            fig.savefig(self.output_dir / "forecast_revenue.png", dpi=120)
        plt.show()

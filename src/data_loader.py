import pandas as pd
from pathlib import Path
from .utils import DATA_RAW_DIR


class DataLoader:
    """Loads all raw competition CSV files from data/raw/."""

    def __init__(self, data_dir=None):
        self.data_dir = Path(data_dir) if data_dir else DATA_RAW_DIR

    def _load(self, name, **kwargs):
        path = self.data_dir / name
        df = pd.read_csv(path, **kwargs)
        print(f"  ✓ {name}: {df.shape[0]:,} rows × {df.shape[1]} cols")
        return df

    def load_all(self):
        """Load all 13 raw tables. Used by Task 2 (full ETL pipeline)."""
        print("Loading raw data...")
        return {
            "orders":      self._load("orders.csv",      parse_dates=["order_date"]),
            "order_items": self._load("order_items.csv"),
            "payments":    self._load("payments.csv"),
            "products":    self._load("products.csv"),
            "customers":   self._load("customers.csv",   parse_dates=["signup_date"]),
            "geography":   self._load("geography.csv"),
            "promotions":  self._load("promotions.csv",  parse_dates=["start_date", "end_date"]),
            "shipments":   self._load("shipments.csv",   parse_dates=["ship_date", "delivery_date"]),
            "returns":     self._load("returns.csv",     parse_dates=["return_date"]),
            "reviews":     self._load("reviews.csv",     parse_dates=["review_date"]),
            "inventory":   self._load("inventory.csv",   parse_dates=["snapshot_date"]),
            "web_traffic": self._load("web_traffic.csv", parse_dates=["date"]),
            "sales":       self._load("sales.csv",       parse_dates=["Date"]),
        }

    def load_sales(self):
        """Load only the daily sales table. Used by Task 3 (forecasting)."""
        return self._load("sales.csv", parse_dates=["Date"])

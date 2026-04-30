import numpy as np
import pandas as pd
from pathlib import Path
from .utils import save_csv, DATA_PROCESSED_DIR


class Preprocessor:
    """
    ETL pipeline for Task 2.
    Transforms 13 raw tables into Tableau-ready dimension and fact tables.
    """

    def __init__(self, data: dict, output_dir=None):
        self.output_dir = Path(output_dir) if output_dir else DATA_PROCESSED_DIR
        self._d = data
        self.orders      = data["orders"]
        self.order_items = data["order_items"]
        self.payments    = data["payments"]
        self.products    = data["products"]
        self.customers   = data["customers"]
        self.geography   = data["geography"]
        self.promotions  = data["promotions"]
        self.shipments   = data["shipments"]
        self.returns     = data["returns"]
        self.reviews     = data["reviews"]
        self.inventory   = data["inventory"]
        self.web_traffic = data["web_traffic"]
        self.sales       = data["sales"]

    # ── Dimension tables ──────────────────────────────────────────────────

    def build_dim_products(self):
        df = self.products.copy()
        df["gross_margin_pct"] = ((df["price"] - df["cogs"]) / df["price"] * 100).round(2)
        df["profit_per_unit"]  = (df["price"] - df["cogs"]).round(2)

        avg_rating = (
            self.reviews.groupby("product_id")["rating"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "avg_rating", "count": "review_count"})
        )
        avg_rating["avg_rating"] = avg_rating["avg_rating"].round(2)

        ret_stats = (
            self.returns.groupby("product_id")
            .agg(
                total_returns=("return_id", "count"),
                total_return_qty=("return_quantity", "sum"),
                total_refund=("refund_amount", "sum"),
            )
            .reset_index()
        )

        df = df.merge(avg_rating, on="product_id", how="left")
        df = df.merge(ret_stats, on="product_id", how="left")
        df[["review_count", "total_returns", "total_return_qty"]] = (
            df[["review_count", "total_returns", "total_return_qty"]].fillna(0).astype(int)
        )
        df["total_refund"] = df["total_refund"].fillna(0)
        return df

    def build_dim_geography(self):
        return self.geography.copy()

    def build_dim_promotions(self):
        return self.promotions.copy()

    def build_dim_customers_rfm(self):
        ref_date = self.orders["order_date"].max() + pd.Timedelta(days=1)

        rfm = self.orders.merge(
            self.payments[["order_id", "payment_value"]], on="order_id", how="left"
        )
        rfm = rfm[rfm["order_status"] != "cancelled"]

        rfm_agg = rfm.groupby("customer_id").agg(
            last_order_date=("order_date", "max"),
            first_order_date=("order_date", "min"),
            frequency=("order_id", "nunique"),
            monetary=("payment_value", "sum"),
            avg_order_value=("payment_value", "mean"),
        ).reset_index()

        rfm_agg["recency_days"]    = (ref_date - rfm_agg["last_order_date"]).dt.days
        rfm_agg["tenure_days"]     = (ref_date - rfm_agg["first_order_date"]).dt.days
        rfm_agg["monetary"]        = rfm_agg["monetary"].round(2)
        rfm_agg["avg_order_value"] = rfm_agg["avg_order_value"].round(2)

        rfm_agg["R_score"] = pd.qcut(rfm_agg["recency_days"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
        rfm_agg["F_score"] = pd.qcut(rfm_agg["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
        rfm_agg["M_score"] = pd.qcut(rfm_agg["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
        rfm_agg["RFM_score"] = rfm_agg["R_score"] * 100 + rfm_agg["F_score"] * 10 + rfm_agg["M_score"]
        rfm_agg["rfm_segment"] = rfm_agg.apply(self._rfm_label, axis=1)

        df = self.customers.merge(rfm_agg, on="customer_id", how="left")
        df = df.merge(
            self.geography[["zip", "region"]].drop_duplicates("zip"), on="zip", how="left"
        )
        df["signup_year"]  = df["signup_date"].dt.year
        df["signup_month"] = df["signup_date"].dt.month
        df["signup_ym"]    = df["signup_date"].dt.to_period("M").astype(str)
        df["frequency"]    = df["frequency"].fillna(0).astype(int)
        df["monetary"]     = df["monetary"].fillna(0)
        df["rfm_segment"]  = df["rfm_segment"].fillna("Never Purchased")
        return df

    @staticmethod
    def _rfm_label(row):
        r, f, m = row["R_score"], row["F_score"], row["M_score"]
        if r >= 4 and f >= 4:
            return "Champions"
        if r >= 3 and f >= 3:
            return "Loyal Customers"
        if r >= 4 and f <= 2:
            return "New Customers"
        if r >= 3 and f >= 1 and m >= 3:
            return "Potential Loyalists"
        if r <= 2 and f >= 3:
            return "At Risk"
        if r <= 2 and f >= 4 and m >= 4:
            return "Cant Lose Them"
        if r <= 2 and f <= 2:
            return "Lost"
        if r == 3 and f <= 2:
            return "About To Sleep"
        return "Need Attention"

    # ── Fact tables ───────────────────────────────────────────────────────

    def build_fact_orders(self):
        fact = self.order_items.copy()
        fact = fact.merge(
            self.orders[["order_id", "order_date", "customer_id", "zip",
                         "order_status", "payment_method", "device_type", "order_source"]],
            on="order_id", how="left",
        )
        fact = fact.merge(
            self.products[["product_id", "product_name", "category", "segment",
                           "size", "color", "price", "cogs"]],
            on="product_id", how="left",
        )
        fact = fact.merge(
            self.payments[["order_id", "payment_value", "installments"]],
            on="order_id", how="left",
        )
        fact = fact.merge(
            self.geography[["zip", "city", "region"]].drop_duplicates("zip"),
            on="zip", how="left",
        )

        fact["line_revenue"]      = (fact["quantity"] * fact["unit_price"]).round(2)
        fact["line_cost"]         = (fact["quantity"] * fact["cogs"]).round(2)
        fact["line_gross_profit"] = (fact["line_revenue"] - fact["line_cost"]).round(2)
        fact["line_margin_pct"]   = np.where(
            fact["line_revenue"] > 0,
            (fact["line_gross_profit"] / fact["line_revenue"] * 100).round(2), 0,
        )
        fact["has_promo"]        = (~fact["promo_id"].isna() & (fact["promo_id"] != "")).astype(int)
        fact["has_double_promo"] = (~fact["promo_id_2"].isna() & (fact["promo_id_2"] != "")).astype(int)
        fact["discount_pct"]     = np.where(
            fact["line_revenue"] + fact["discount_amount"] > 0,
            (fact["discount_amount"] / (fact["line_revenue"] + fact["discount_amount"]) * 100).round(2), 0,
        )
        fact["order_year"]     = fact["order_date"].dt.year
        fact["order_month"]    = fact["order_date"].dt.month
        fact["order_quarter"]  = fact["order_date"].dt.quarter
        fact["order_dow"]      = fact["order_date"].dt.dayofweek
        fact["order_dow_name"] = fact["order_date"].dt.day_name()
        fact["order_ym"]       = fact["order_date"].dt.to_period("M").astype(str)
        return fact

    def build_fact_returns(self):
        df = self.returns.copy()
        df = df.merge(
            self.products[["product_id", "product_name", "category", "segment",
                           "size", "color", "price", "cogs"]],
            on="product_id", how="left",
        )
        df = df.merge(
            self.orders[["order_id", "order_date", "customer_id", "order_source", "device_type"]],
            on="order_id", how="left",
        )
        df["days_to_return"] = (df["return_date"] - df["order_date"]).dt.days
        df["return_year"]    = df["return_date"].dt.year
        df["return_month"]   = df["return_date"].dt.month
        df["return_ym"]      = df["return_date"].dt.to_period("M").astype(str)
        return df

    def build_fact_shipments(self):
        df = self.shipments.copy()
        df = df.merge(
            self.orders[["order_id", "order_date", "zip", "order_status"]],
            on="order_id", how="left",
        )
        df["delivery_days"]   = (df["delivery_date"] - df["ship_date"]).dt.days
        df["processing_days"] = (df["ship_date"] - df["order_date"]).dt.days
        df["total_lead_time"] = (df["delivery_date"] - df["order_date"]).dt.days
        df = df.merge(
            self.geography[["zip", "region", "city"]].drop_duplicates("zip"),
            on="zip", how="left",
        )
        df["ship_year"]  = df["ship_date"].dt.year
        df["ship_month"] = df["ship_date"].dt.month
        df["ship_ym"]    = df["ship_date"].dt.to_period("M").astype(str)
        df["delivery_bucket"] = pd.cut(
            df["delivery_days"],
            bins=[-1, 2, 5, 7, 14, 999],
            labels=["1-2 days", "3-5 days", "6-7 days", "8-14 days", "15+ days"],
        )
        return df

    def build_fact_sales(self):
        df = self.sales.copy()
        df.columns = ["date", "revenue", "cogs"]
        df["gross_profit"]     = (df["revenue"] - df["cogs"]).round(2)
        df["gross_margin_pct"] = (df["gross_profit"] / df["revenue"] * 100).round(2)
        df["year"]         = df["date"].dt.year
        df["month"]        = df["date"].dt.month
        df["quarter"]      = df["date"].dt.quarter
        df["day_of_week"]  = df["date"].dt.dayofweek
        df["dow_name"]     = df["date"].dt.day_name()
        df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
        df["year_month"]   = df["date"].dt.to_period("M").astype(str)

        df = df.sort_values("date")
        df["revenue_ma7"]  = df["revenue"].rolling(7,  min_periods=1).mean().round(2)
        df["revenue_ma30"] = df["revenue"].rolling(30, min_periods=1).mean().round(2)
        df["cogs_ma7"]     = df["cogs"].rolling(7,  min_periods=1).mean().round(2)
        df["cogs_ma30"]    = df["cogs"].rolling(30, min_periods=1).mean().round(2)

        df["revenue_ly"] = df["revenue"].shift(365)
        df["yoy_growth_pct"] = np.where(
            df["revenue_ly"] > 0,
            ((df["revenue"] - df["revenue_ly"]) / df["revenue_ly"] * 100).round(2),
            np.nan,
        )
        df.drop(columns=["revenue_ly"], inplace=True)
        return df

    def build_fact_inventory(self):
        df = self.inventory.copy()
        df = df.merge(
            self.products[["product_id", "price", "cogs"]].rename(
                columns={"price": "product_price", "cogs": "product_cogs"}
            ),
            on="product_id", how="left",
        )
        df["inventory_value_retail"] = (df["stock_on_hand"] * df["product_price"]).round(2)
        df["inventory_value_cost"]   = (df["stock_on_hand"] * df["product_cogs"]).round(2)
        df["inventory_health"] = df.apply(self._inv_health, axis=1)
        return df

    @staticmethod
    def _inv_health(row):
        if row["stockout_flag"] == 1:
            return "Stockout"
        if row["overstock_flag"] == 1:
            return "Overstock"
        if row["reorder_flag"] == 1:
            return "Reorder Needed"
        return "Healthy"

    def build_fact_web_traffic(self):
        df = self.web_traffic.copy()
        df.rename(columns={"date": "traffic_date"}, inplace=True)
        df["year"]              = df["traffic_date"].dt.year
        df["month"]             = df["traffic_date"].dt.month
        df["year_month"]        = df["traffic_date"].dt.to_period("M").astype(str)
        df["pages_per_session"] = (df["page_views"] / df["sessions"]).round(2)
        return df

    # ── Aggregate tables ──────────────────────────────────────────────────

    def build_agg_cohort_retention(self):
        active_orders = self.orders[self.orders["order_status"] != "cancelled"]

        first_order = (
            active_orders.groupby("customer_id")["order_date"].min().reset_index()
        )
        first_order.columns = ["customer_id", "cohort_date"]
        first_order["cohort_month"] = first_order["cohort_date"].dt.to_period("M")

        oc = active_orders[["order_id", "customer_id", "order_date"]].copy()
        oc["order_month"] = oc["order_date"].dt.to_period("M")
        oc = oc.merge(first_order[["customer_id", "cohort_month"]], on="customer_id")
        oc["period_number"] = (
            (oc["order_month"].dt.year  - oc["cohort_month"].dt.year)  * 12
            + (oc["order_month"].dt.month - oc["cohort_month"].dt.month)
        )

        cohort_sizes = oc.groupby("cohort_month")["customer_id"].nunique().reset_index()
        cohort_sizes.columns = ["cohort_month", "cohort_size"]

        retention = oc.groupby(["cohort_month", "period_number"])["customer_id"].nunique().reset_index()
        retention.columns = ["cohort_month", "period_number", "active_customers"]
        retention = retention.merge(cohort_sizes, on="cohort_month")
        retention["retention_rate"] = (retention["active_customers"] / retention["cohort_size"] * 100).round(2)
        retention["cohort_month"] = retention["cohort_month"].astype(str)
        retention = retention[retention["period_number"] <= 24]
        return retention

    def build_agg_monthly_summary(self, fact_sales=None):
        if fact_sales is None:
            fact_sales = self.build_fact_sales()

        monthly_sales = (
            fact_sales.groupby("year_month")
            .agg(
                revenue=("revenue", "sum"),
                cogs=("cogs", "sum"),
                gross_profit=("gross_profit", "sum"),
                avg_daily_rev=("revenue", "mean"),
                days_in_month=("revenue", "count"),
            )
            .reset_index()
        )
        monthly_sales["gross_margin_pct"] = (
            monthly_sales["gross_profit"] / monthly_sales["revenue"] * 100
        ).round(2)

        orders_monthly = self.orders.copy()
        orders_monthly["year_month"] = orders_monthly["order_date"].dt.to_period("M").astype(str)
        mo = (
            orders_monthly.groupby("year_month")
            .agg(
                total_orders=("order_id", "nunique"),
                unique_customers=("customer_id", "nunique"),
                cancelled_orders=("order_status", lambda x: (x == "cancelled").sum()),
            )
            .reset_index()
        )
        mo["cancel_rate_pct"] = (mo["cancelled_orders"] / mo["total_orders"] * 100).round(2)

        returns_monthly = self.returns.copy()
        returns_monthly["year_month"] = returns_monthly["return_date"].dt.to_period("M").astype(str)
        mr = (
            returns_monthly.groupby("year_month")
            .agg(total_returns=("return_id", "count"), total_refund=("refund_amount", "sum"))
            .reset_index()
        )

        monthly = monthly_sales.merge(mo, on="year_month", how="left")
        monthly = monthly.merge(mr, on="year_month", how="left")
        monthly["total_returns"] = monthly["total_returns"].fillna(0).astype(int)
        monthly["total_refund"]  = monthly["total_refund"].fillna(0)
        monthly["return_rate_pct"] = np.where(
            monthly["total_orders"] > 0,
            (monthly["total_returns"] / monthly["total_orders"] * 100).round(2), 0,
        )
        monthly["aov"] = (monthly["revenue"] / monthly["total_orders"]).round(2)
        monthly = monthly.sort_values("year_month")
        monthly["revenue_prev"] = monthly["revenue"].shift(1)
        monthly["mom_growth_pct"] = np.where(
            monthly["revenue_prev"] > 0,
            ((monthly["revenue"] - monthly["revenue_prev"]) / monthly["revenue_prev"] * 100).round(2),
            np.nan,
        )
        monthly.drop(columns=["revenue_prev"], inplace=True)
        return monthly

    def build_agg_reviews(self):
        df = self.reviews.merge(
            self.products[["product_id", "category", "segment"]], on="product_id", how="left"
        )
        df["review_ym"] = df["review_date"].dt.to_period("M").astype(str)
        summary = (
            df.groupby(["review_ym", "category"])
            .agg(
                avg_rating=("rating", "mean"),
                review_count=("review_id", "count"),
                pct_5_star=("rating", lambda x: (x == 5).mean() * 100),
                pct_1_star=("rating", lambda x: (x == 1).mean() * 100),
            )
            .reset_index()
        )
        summary[["avg_rating", "pct_5_star", "pct_1_star"]] = summary[
            ["avg_rating", "pct_5_star", "pct_1_star"]
        ].round(2)
        return summary

    # ── Run all ───────────────────────────────────────────────────────────

    def run_all(self):
        """Run the full ETL pipeline and save all 13 tables to output_dir."""
        print("\nBuilding Tableau-ready tables...")
        fact_sales = self.build_fact_sales()

        tables = {
            "dim_products.csv":          self.build_dim_products(),
            "dim_geography.csv":         self.build_dim_geography(),
            "dim_promotions.csv":        self.build_dim_promotions(),
            "dim_customers_rfm.csv":     self.build_dim_customers_rfm(),
            "fact_orders_enriched.csv":  self.build_fact_orders(),
            "fact_returns_enriched.csv": self.build_fact_returns(),
            "fact_shipments_enriched.csv": self.build_fact_shipments(),
            "fact_sales_daily.csv":      fact_sales,
            "fact_inventory.csv":        self.build_fact_inventory(),
            "fact_web_traffic.csv":      self.build_fact_web_traffic(),
            "agg_cohort_retention.csv":  self.build_agg_cohort_retention(),
            "agg_monthly_summary.csv":   self.build_agg_monthly_summary(fact_sales),
            "agg_reviews_summary.csv":   self.build_agg_reviews(),
        }

        for name, df in tables.items():
            save_csv(df, name, self.output_dir)

        print(f"\n✅ {len(tables)} tables saved to {self.output_dir}")
        return tables

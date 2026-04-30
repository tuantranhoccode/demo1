import numpy as np
import pandas as pd


PROMO_SCHEDULE = [
    # (name, start_month, start_day, duration_days, discount_pct, recurrence)
    # recurrence: True = every year, 'odd' = odd years only
    ("spring_sale",    3, 18, 30, 12,   True),
    ("mid_year",       6, 23, 29, 18,   True),
    ("fall_launch",    8, 30, 32, 10,   True),
    ("year_end",      11, 18, 45, 20,   True),
    ("urban_blowout",  7, 30, 33, None, "odd"),
    ("rural_special",  1, 30, 30, 15,   "odd"),
]

TET_DATES = {
    2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
    2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16",
    2019: "2019-02-05", 2020: "2020-01-25", 2021: "2021-02-12",
    2022: "2022-02-01", 2023: "2023-01-22", 2024: "2024-02-10",
}

VN_FIXED_HOLIDAYS = [
    (1,  1,  "new_year"),
    (3,  8,  "womens_day"),
    (4,  30, "reunification"),
    (5,  1,  "labor_day"),
    (9,  2,  "national_day"),
    (10, 20, "vn_womens_day"),
    (11, 11, "dd_1111"),
    (12, 12, "dd_1212"),
    (12, 24, "christmas_eve"),
    (12, 25, "christmas"),
]


class FeatureEngineer:
    """
    Builds calendar, promotion, and historical seasonal features for time-series forecasting.
    All features are derived purely from date or historical reference data.
    """

    def __init__(self):
        self._tet_lut = {y: pd.Timestamp(v) for y, v in TET_DATES.items()}
        self._md_maps = {}

    def build_features(self, dates, reference_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Return a feature DataFrame for the given date series or DatetimeIndex.
        If reference_df is provided, historical (Month-Day) means are computed.
        """
        df = pd.DataFrame({"Date": pd.DatetimeIndex(dates)})
        d = df["Date"]

        # Basic calendar
        df["year"]    = d.dt.year
        df["month"]   = d.dt.month
        df["day"]     = d.dt.day
        df["dow"]     = d.dt.dayofweek
        df["doy"]     = d.dt.dayofyear
        df["quarter"] = d.dt.quarter
        df["is_weekend"]    = (df["dow"] >= 5).astype(int)
        df["days_to_eom"]   = d.dt.days_in_month - df["day"]
        df["days_from_som"] = df["day"] - 1
        df["dim"]           = d.dt.days_in_month

        # Seasonal Interactions
        df["dow_month"] = df["dow"] * 12 + df["month"]
        df["is_tax_season"] = df["month"].isin([3, 4]).astype(int)
        
        # 1. Payday features (15th and end of month are usually high-sales days)
        df["is_payday"] = df["day"].isin([15, 16, 28, 29, 30, 31]).astype(int)
        df["month_progress"] = df["day"] / df["dim"]

        # Edge-of-month flags
        for k in [1, 2, 3]:
            df[f"is_last{k}"]  = (df["days_to_eom"]  <= k - 1).astype(int)
            df[f"is_first{k}"] = (df["days_from_som"] <= k - 1).astype(int)

        # Trend and regime
        df["t_days"]         = (d - pd.Timestamp("2020-01-01")).dt.days
        df["t_years"]        = df["t_days"] / 365.25
        df["regime_pre2019"] = (df["year"] <= 2018).astype(int)
        df["regime_2019"]    = (df["year"] == 2019).astype(int)
        df["regime_post2019"]= (df["year"] >= 2020).astype(int)

        # Fourier terms
        TAU = 2 * np.pi
        for k in (1, 2, 3, 4, 5):
            df[f"sin_y{k}"] = np.sin(TAU * k * df["doy"] / 365.25)
            df[f"cos_y{k}"] = np.cos(TAU * k * df["doy"] / 365.25)
        for k in (1, 2):
            df[f"sin_w{k}"] = np.sin(TAU * k * df["dow"] / 7.0)
            df[f"cos_w{k}"] = np.cos(TAU * k * df["dow"] / 7.0)
        for k in (1, 2):
            df[f"sin_m{k}"] = np.sin(TAU * k * (df["day"] - 1) / df["dim"])
            df[f"cos_m{k}"] = np.cos(TAU * k * (df["day"] - 1) / df["dim"])

        # Fixed public holidays
        for (m, dd, name) in VN_FIXED_HOLIDAYS:
            df[f"hol_{name}"] = ((df["month"] == m) & (df["day"] == dd)).astype(int)

        # Tet lunar distance
        diffs = np.array([self._nearest_tet_diff(dd) for dd in d])
        df["tet_days_diff"] = diffs
        df["tet_in_7"]      = (np.abs(diffs) <= 7).astype(int)
        df["tet_in_14"]     = (np.abs(diffs) <= 14).astype(int)
        df["tet_before_7"]  = ((diffs >= -7) & (diffs < 0)).astype(int)
        df["tet_after_7"]   = ((diffs > 0)   & (diffs <= 7)).astype(int)
        df["tet_on"]        = (diffs == 0).astype(int)

        # Black Friday (last Friday of November)
        df["hol_black_friday"] = [self._is_black_friday(dd) for dd in d]

        # Promotion windows
        yrs = sorted(df["year"].unique().tolist())
        for (name, sm, sd, dur, disc, recur) in PROMO_SCHEDULE:
            in_prom = np.zeros(len(df), dtype=int)
            since   = np.full(len(df), -1.0)
            until   = np.full(len(df), -1.0)
            discount= np.zeros(len(df))
            for y in range(min(yrs) - 1, max(yrs) + 2):
                if recur == "odd" and y % 2 == 0:
                    continue
                start = pd.Timestamp(year=y, month=sm, day=sd)
                end   = start + pd.Timedelta(days=dur)
                mask  = (d >= start) & (d <= end)
                in_prom[mask] = 1
                since[mask]   = (d[mask] - start).dt.days
                until[mask]   = (end - d[mask]).dt.days
                discount[mask]= disc or 0
            df[f"promo_{name}"]       = in_prom
            df[f"promo_{name}_since"] = since
            df[f"promo_{name}_until"] = until
            df[f"promo_{name}_disc"]  = discount

        # 5. Target-based Seasonality (MD Encoding)
        if reference_df is not None:
            ref = reference_df.copy()
            ref["md"] = ref["Date"].dt.strftime("%m-%d")
            for target in ["Revenue", "COGS"]:
                m_map = ref.groupby("md")[target].mean()
                self._md_maps[target] = m_map
                df[f"{target}_md"] = d.dt.strftime("%m-%d").map(m_map).fillna(m_map.mean())
        elif self._md_maps:
            # Use cached maps for test sets
            for target, m_map in self._md_maps.items():
                df[f"{target}_md"] = d.dt.strftime("%m-%d").map(m_map).fillna(m_map.mean())

        return df

    def build_promo_regressors(self, dates) -> pd.DataFrame:
        """Return only the promo indicator columns (used as Prophet regressors)."""
        full = self.build_features(dates)
        promo_cols = [c for c in full.columns if c.startswith("promo_") and c.count("_") == 1]
        return full[["Date"] + promo_cols].rename(columns={"Date": "ds"})

    def feature_columns(self, feat_df: pd.DataFrame) -> list:
        """Return the model feature column names (excludes Date, Revenue, COGS)."""
        non_feat = {"Date", "Revenue", "COGS"}
        return [c for c in feat_df.columns if c not in non_feat]

    # ── Helpers ───────────────────────────────────────────────────────────

    def _nearest_tet_diff(self, dd):
        cands = [
            self._tet_lut.get(dd.year),
            self._tet_lut.get(dd.year - 1),
            self._tet_lut.get(dd.year + 1),
        ]
        valid = [(dd - c).days for c in cands if c is not None and abs((dd - c).days) <= 45]
        return min(valid) if valid else 999

    @staticmethod
    def _is_black_friday(dd) -> int:
        if dd.month != 11:
            return 0
        last = pd.Timestamp(year=dd.year, month=11, day=30)
        last_fri = last - pd.Timedelta(days=(last.dayofweek - 4) % 7)
        return int(dd == last_fri)

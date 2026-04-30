import numpy as np
import pandas as pd
import lightgbm as lgb
from prophet import Prophet
from sklearn.linear_model import Ridge

from .utils import OUTPUTS_DIR
from .feature_engineering import FeatureEngineer


# LightGBM hyperparameters shared across all boosted models
_LGB_PARAMS = dict(
    objective="regression", metric="mae",
    learning_rate=0.03, num_leaves=63,
    min_data_in_leaf=30,
    feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=5,
    lambda_l2=1.0, seed=42, verbosity=-1,
)

# Ensemble weights and calibration constants
_ALPHA       = 0.70   # specialist vs base LGB blend (higher specialist for MAE)
_CAL_REV     = 1.21   # Fine-tuned for MAE (Revenue)
_CAL_COGS    = 1.27   # Fine-tuned for MAE (COGS)
_BETA_MARGIN = 0.35   # Slightly higher historical anchor for margin

# Quarter-specific boosts for the specialist LightGBM models
_Q_BOOST = {1: 2.0, 2: 3.0, 3: 1.5, 4: 2.0}


class ForecastingPipeline:
    """
    Three-layer ensemble: Ridge + LightGBM (base + Q-specialists) + Prophet.
    Call fit() then predict() then save_submission().
    """

    def __init__(self, feature_engineer: FeatureEngineer = None):
        self.fe = feature_engineer or FeatureEngineer()
        self._feat_df      = None
        self._feature_cols = None
        self._X_tr         = None
        self._y_rev        = None
        self._y_cog        = None
        self._sample_w     = None
        self._submission   = None

    # ── Public API ────────────────────────────────────────────────────────

    def fit(self, sales_df: pd.DataFrame):
        """Build features and train all models on the training DataFrame."""
        # Use sales_df as reference for target-based encoding
        feat = self.fe.build_features(sales_df["Date"], reference_df=sales_df)
        feat["Revenue"] = sales_df["Revenue"].values
        feat["COGS"]    = sales_df["COGS"].values
        self._feat_df = feat
        self._feature_cols = self.fe.feature_columns(feat)

        self._X_tr  = feat[self._feature_cols].values.astype(float)
        self._y_rev = np.log(feat["Revenue"].values)
        self._y_cog = np.log(feat["COGS"].values)

        years = feat["Date"].dt.year.values
        self._sample_w = np.full(len(years), 0.01)
        self._sample_w[(years >= 2014) & (years <= 2018)] = 1.0

        print("Training Ridge...")
        self._ridge_rev, self._stats_rev = self._train_ridge(self._X_tr, self._y_rev)
        self._ridge_cog, self._stats_cog = self._train_ridge(self._X_tr, self._y_cog)

        print("Training LightGBM base...")
        self._lgb_rev, _ = self._train_lgb(self._X_tr, self._y_rev, self._sample_w)
        self._lgb_cog, _ = self._train_lgb(self._X_tr, self._y_cog, self._sample_w)

        print("Training Prophet...")
        self._prophet_rev = self._train_prophet(sales_df, target="Revenue")
        self._prophet_cog = self._train_prophet(sales_df, target="COGS")

        print("Training Q-Specialists (8 models)...")
        self._spec_rev, self._spec_cog = self._train_q_specialists()

        print("✅ All models trained.")
        return self

    def predict(self, test_dates) -> pd.DataFrame:
        """Generate predictions for the given test date range."""
        test_df = self.fe.build_features(test_dates)
        X_te    = test_df[self._feature_cols].values.astype(float)

        # Ridge
        p_rd_rev = np.exp(self._apply_ridge(self._ridge_rev, self._stats_rev, X_te))
        p_rd_cog = np.exp(self._apply_ridge(self._ridge_cog, self._stats_cog, X_te))

        # LGB base
        p_lgb_rev = np.exp(self._lgb_rev.predict(X_te))
        p_lgb_cog = np.exp(self._lgb_cog.predict(X_te))

        # Prophet
        vdf = (
            pd.DataFrame({"ds": test_df["Date"]})
            .merge(self.fe.build_promo_regressors(test_df["Date"]), on="ds")
        )
        p_pr_rev = np.exp(self._prophet_rev.predict(vdf)["yhat"].values)
        p_pr_cog = np.exp(self._prophet_cog.predict(vdf)["yhat"].values)

        # Q-specialists assembled by quarter
        Q_test = test_df["Date"].dt.quarter.values
        lgb_spec_rev = np.zeros(len(test_dates))
        lgb_spec_cog = np.zeros(len(test_dates))
        for q in [1, 2, 3, 4]:
            mask = Q_test == q
            lgb_spec_rev[mask] = np.exp(self._spec_rev[q].predict(X_te))[mask]
            lgb_spec_cog[mask] = np.exp(self._spec_cog[q].predict(X_te))[mask]

        # Layer 1: blend specialist + base LGB
        lgb_blend_rev = _ALPHA * lgb_spec_rev + (1 - _ALPHA) * p_lgb_rev
        lgb_blend_cog = _ALPHA * lgb_spec_cog + (1 - _ALPHA) * p_lgb_cog

        # Layer 2: 3-way blend (Optimized weights for MAE)
        raw_rev = 0.15 * p_pr_rev + 0.05 * p_rd_rev + 0.80 * lgb_blend_rev
        raw_cog = 0.15 * p_pr_cog + 0.05 * p_rd_cog + 0.80 * lgb_blend_cog

        # Layer 3: global calibration + Clipping (prevent negative or extreme low values)
        final_rev = np.maximum(raw_rev * _CAL_REV, 100.0)
        final_cog = np.maximum(raw_cog * _CAL_COGS, 100.0)

        self._submission = pd.DataFrame({
            "Date":    test_df["Date"].dt.strftime("%Y-%m-%d").values,
            "Revenue": final_rev,
            "COGS":    final_cog,
        })
        return self._submission

    def save_submission(self, output_dir=None):
        """Save submission.csv and a margin-adjusted variant."""
        import os
        from pathlib import Path

        out = Path(output_dir) if output_dir else OUTPUTS_DIR
        out.mkdir(parents=True, exist_ok=True)

        path_v1 = out / "submission.csv"
        self._submission.to_csv(path_v1, index=False)
        print(f"Saved: {path_v1}")

        path_v2 = out / "submission_v2_margin_fix.csv"
        self._margin_fix(self._submission).to_csv(path_v2, index=False)
        print(f"Saved: {path_v2}")

    # ── Training helpers ──────────────────────────────────────────────────

    @staticmethod
    def _train_ridge(X, y, alpha=3.0):
        df = pd.DataFrame(X)
        mu    = df.mean(axis=0)
        sigma = df.std(axis=0).replace(0, 1)
        model = Ridge(alpha=alpha, random_state=42)
        model.fit((df - mu) / sigma, y)
        return model, (mu, sigma)

    @staticmethod
    def _apply_ridge(model, stats, X):
        mu, sigma = stats
        df = pd.DataFrame(X)
        return model.predict((df - mu) / sigma)

    def _train_lgb(self, X, y, w, n_rounds=5000, early_stop=300):
        split_date = pd.Timestamp("2022-07-04")
        fit_mask = (self._feat_df["Date"] <= split_date).values
        val_mask = ~fit_mask

        probe = lgb.train(
            _LGB_PARAMS,
            lgb.Dataset(X[fit_mask], y[fit_mask], weight=w[fit_mask]),
            num_boost_round=n_rounds,
            valid_sets=[lgb.Dataset(X[val_mask], y[val_mask])],
            callbacks=[
                lgb.early_stopping(early_stop, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        model = lgb.train(
            _LGB_PARAMS,
            lgb.Dataset(X, y, weight=w),
            num_boost_round=probe.best_iteration,
        )
        return model, probe.best_iteration

    def _train_prophet(self, sales_df, target: str):
        log_target = np.log(sales_df[target])
        train_df = pd.DataFrame({"ds": sales_df["Date"], "y": log_target}).merge(
            self.fe.build_promo_regressors(sales_df["Date"]), on="ds"
        )
        train_df = train_df[train_df["ds"] >= "2020-01-01"]

        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,
        )
        for col in [c for c in train_df.columns if c.startswith("promo_")]:
            m.add_regressor(col)
        m.fit(train_df)
        return m

    def _train_q_specialists(self):
        spec_rev, spec_cog = {}, {}
        Q_train = self._feat_df["Date"].dt.quarter.values
        for q in [1, 2, 3, 4]:
            w = self._sample_w.copy()
            w[Q_train == q] *= _Q_BOOST[q]
            print(f"  Q{q} Revenue...")
            spec_rev[q], _ = self._train_lgb(self._X_tr, self._y_rev, w, n_rounds=3000, early_stop=200)
            print(f"  Q{q} COGS...")
            spec_cog[q], _ = self._train_lgb(self._X_tr, self._y_cog, w, n_rounds=3000, early_stop=200)
        return spec_rev, spec_cog

    # ── Post-processing ───────────────────────────────────────────────────

    def _margin_fix(self, sub: pd.DataFrame) -> pd.DataFrame:
        """Mean-preserving margin fix: anchors Q-level COGS/Revenue ratio to recent history."""
        sales = self._feat_df[["Date", "Revenue", "COGS"]].copy()
        sales["Q"] = sales["Date"].dt.quarter
        sales["Y"] = sales["Date"].dt.year

        recent_margin = {
            q: (
                sales[(sales["Q"] == q) & (sales["Y"] >= 2020)]["COGS"].sum()
                / sales[(sales["Q"] == q) & (sales["Y"] >= 2020)]["Revenue"].sum()
            )
            for q in [1, 2, 3, 4]
        }

        result = sub.copy()
        target_cog_mean = result["COGS"].mean()
        result["_dt"] = pd.to_datetime(result["Date"])
        result["_q"]  = result["_dt"].dt.quarter

        for q in [1, 2, 3, 4]:
            mask = result["_q"] == q
            hist_cog = result.loc[mask, "Revenue"] * recent_margin[q]
            result.loc[mask, "COGS"] = (
                (1 - _BETA_MARGIN) * result.loc[mask, "COGS"] + _BETA_MARGIN * hist_cog
            )

        scale = target_cog_mean / result["COGS"].mean()
        result["COGS"] *= scale
        return result[["Date", "Revenue", "COGS"]]

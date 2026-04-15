import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict

from src.pir_utils import position_adjusted_zscore


# Features fed into the Ridge regression.
# All are z-scored within position groups before entry.
# Do NOT include raw pts/fga (target leakage) or mp (that's a weight, not a signal).
OFFENSIVE_FEATURES = [
    "ts_pct",        # true shooting % — best single shooting efficiency metric
    "ftr",           # free throw attempt rate — aggressiveness / drawing fouls
    "threepar",      # three-point attempt rate — shot profile
    "tov_pct",       # turnover % — negative predictor
    "ast_per_min",   # assists per minute — playmaking
    "orb_per_min",   # offensive rebounds per minute — second chance creation
]


def fit_offensive_model(df: pd.DataFrame):
    """Fit a Ridge regression predicting ORTG from individual offensive features.

    Returns
    -------
    model : fitted RidgeCV instance (use model.alpha_ and model.coef_ for reporting)
    df    : input dataframe with 'offense_score_raw' column added
            (out-of-fold predictions for players in the model sample; NaN otherwise)
    coef_df : DataFrame of feature coefficients sorted by |coef|
    cv_r2   : 5-fold cross-validated R² (the number to trust)
    """
    df = df.copy()
    feature_cols = [f"{f}_z" for f in OFFENSIVE_FEATURES]

    # Apply position-adjusted z-scores to every feature (Problem 4 fix)
    for f in OFFENSIVE_FEATURES:
        df[f"{f}_z"] = position_adjusted_zscore(df, f)

    model_df = df.dropna(subset=feature_cols + ["prpg"]).copy()

    X = model_df[feature_cols].values
    y = model_df["prpg"].values

    # Step 1: RidgeCV selects alpha via internal 5-fold CV (Problem 1 fix)
    ridge_cv = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5, scoring="r2")
    ridge_cv.fit(X, y)

    # Step 2: generate out-of-fold predictions at the selected alpha (Problem 1 fix)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(Ridge(alpha=ridge_cv.alpha_), X, y, cv=kf)

    cv_r2       = r2_score(y, oof_preds)
    in_sample_r2 = r2_score(y, ridge_cv.predict(X))

    # Step 3: write OOF predictions back — these are used in the composite
    model_df["offense_score_raw"] = oof_preds

    # Step 4: players missing any feature get NaN, not an imputed score
    df["offense_score_raw"] = np.nan
    df.loc[model_df.index, "offense_score_raw"] = model_df["offense_score_raw"]

    coef_df = pd.DataFrame({
        "feature":     [f"{f}_z" for f in OFFENSIVE_FEATURES],
        "coefficient": ridge_cv.coef_,
    }).sort_values("coefficient", key=abs, ascending=False)

    print(f"\n[Offensive Model]  (target: prpg — Torvik pace-adj production grade)")
    print(f"  Features: {', '.join(feature_cols)}")
    print(f"  n = {len(model_df)}")
    print(f"  Selected alpha (RidgeCV): {ridge_cv.alpha_}")
    print(f"  CV R\u00b2 (5-fold, out-of-sample): {cv_r2:.3f}")
    print(f"  In-sample R\u00b2 (for reference only, do not use): {in_sample_r2:.3f}")
    print(f"\n  Coefficients:")
    print(coef_df.to_string(index=False))

    if cv_r2 < 0.35:
        print(
            "\n  WARNING: CV R\u00b2 is below 0.35. Model is weakly predictive.\n"
            "  Consider reviewing features or data quality before trusting rankings."
        )

    return ridge_cv, df, coef_df, cv_r2

"""Feature-engineer, train, tune, and serialize the match-outcome predictor.

Loads the historical FIFA World Cup dataset (1930-2022, with a 2026 fixture
list that has no labels yet), builds the feature set described in the
project README, trains a `LogisticRegression` baseline and a tuned
`XGBClassifier`, evaluates both with 5-fold cross-validation, computes SHAP
values for interpretability, and serializes the best model plus a per-team
feature lookup table (used by the predictor page to build hypothetical
matchups) to ``models/``.

Usage:
    python scripts/train_model.py [--trials 100] [--cv-folds 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from scripts.utils import find_col, normalize_team_name

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw" / "fifa_world_cup_history"
RAW_LIVE_DIR = ROOT_DIR / "data" / "raw" / "fifa_world_cup_2026"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

CLASS_LABELS: list[str] = ["away_win", "draw", "home_win"]

FEATURE_COLUMNS: list[str] = [
    "home_ranking",
    "away_ranking",
    "home_form",
    "away_form",
    "home_avg_goals_scored",
    "away_avg_goals_scored",
    "home_avg_goals_conceded",
    "away_avg_goals_conceded",
    "home_xg_avg",
    "away_xg_avg",
    "ranking_diff",
    "is_knockout",
]

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _load_csv(patterns: list[str]) -> pd.DataFrame | None:
    """Load the first CSV under ``RAW_DIR`` matching one of ``patterns``.

    Args:
        patterns: Ordered glob patterns to try.

    Returns:
        Loaded DataFrame, or ``None`` if no file matched.
    """
    for pattern in patterns:
        matches = sorted(RAW_DIR.rglob(pattern))
        if matches:
            return pd.read_csv(matches[0])
    return None


def load_historical() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load the labeled training set and the unlabeled 2026 test set.

    Returns:
        Tuple of ``(train_df, test_df)``. ``test_df`` is ``None`` if not found.

    Raises:
        SystemExit: If no training data can be located.
    """
    train_df = _load_csv(["*train*.csv"])
    if train_df is None:
        train_df = _load_csv(["*.csv"])
    if train_df is None:
        sys.exit(f"No historical training CSV found under {RAW_DIR}.")
    test_df = _load_csv(["*test*.csv"])
    return train_df, test_df


def load_live_2026_matches() -> pd.DataFrame | None:
    """Load the live 2026 tournament's matches, if already downloaded/preprocessed.

    Used so the predictor's team-reference table (ranking/form/goals lookup)
    is built primarily from actual 2026 form rather than only historical
    proxies — real, current data beats a stale average when it's available.

    Returns:
        Raw 2026 matches DataFrame, or ``None`` if not found.
    """
    if not RAW_LIVE_DIR.exists():
        return None
    for pattern in ["*match*.csv"]:
        matches = sorted(RAW_LIVE_DIR.rglob(pattern))
        if matches:
            return pd.read_csv(matches[0])
    return None


def _derive_is_knockout(df: pd.DataFrame) -> pd.Series:
    """Infer a boolean knockout-stage flag from a round/stage text column.

    Args:
        df: DataFrame that may contain a round/stage/group column.

    Returns:
        Boolean series, ``False`` (group stage) when no round info exists.
    """
    round_col = find_col(df, ["round", "stage", "phase", "group"])
    if round_col is None:
        return pd.Series(False, index=df.index)
    text = df[round_col].astype(str).str.lower()
    knockout_keywords = ["knockout", "round of 16", "quarter", "semi", "final", "third place"]
    return text.str.contains("|".join(knockout_keywords), na=False) & ~text.str.contains(
        "group", na=False
    )


def _derive_target(df: pd.DataFrame) -> pd.Series | None:
    """Derive the 3-class match outcome target.

    Prefers an explicit result/outcome column; falls back to comparing
    home/away score columns.

    Args:
        df: DataFrame with either a result column or score columns.

    Returns:
        Series of labels from ``CLASS_LABELS``, or ``None`` if no result
        information is available (e.g. the unlabeled 2026 fixture set).
    """
    result_col = find_col(df, ["result", "outcome", "target", "match_result"])
    if result_col is not None:
        mapping = {
            "h": "home_win",
            "home": "home_win",
            "home_win": "home_win",
            "1": "home_win",
            "d": "draw",
            "draw": "draw",
            "tie": "draw",
            "x": "draw",
            "a": "away_win",
            "away": "away_win",
            "away_win": "away_win",
            "2": "away_win",
        }
        return df[result_col].astype(str).str.lower().map(mapping)

    home_score_col = find_col(df, ["home_score", "home_goals", "score_home"])
    away_score_col = find_col(df, ["away_score", "away_goals", "score_away"])
    if home_score_col and away_score_col:
        diff = df[home_score_col] - df[away_score_col]
        return pd.Series(
            np.select([diff > 0, diff == 0], ["home_win", "draw"], default="away_win"),
            index=df.index,
        )
    return None


def _rolling_team_features(df: pd.DataFrame) -> pd.DataFrame | None:
    """Compute rolling form/goals features from a match log, if possible.

    For each match, uses each team's previous 5 matches (chronologically) to
    compute average points won (form), goals scored, and goals conceded.

    Args:
        df: Match log with date, home/away team, and score columns.

    Returns:
        DataFrame indexed like ``df`` with the four rolling columns, or
        ``None`` if the required columns aren't present.
    """
    date_col = find_col(df, ["date", "match_date"])
    home_col = find_col(df, ["home_team", "home", "team_home"])
    away_col = find_col(df, ["away_team", "away", "team_away"])
    home_score_col = find_col(df, ["home_score", "home_goals", "score_home"])
    away_score_col = find_col(df, ["away_score", "away_goals", "score_away"])
    if not all([date_col, home_col, away_col, home_score_col, away_score_col]):
        return None

    work = df[[date_col, home_col, away_col, home_score_col, away_score_col]].copy()
    work.columns = ["date", "home", "away", "home_score", "away_score"]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["_row_id"] = df.index

    long_rows = []
    for _, row in work.iterrows():
        long_rows.append(
            {
                "date": row["date"],
                "team": row["home"],
                "goals_for": row["home_score"],
                "goals_against": row["away_score"],
                "points": 3.0 if row["home_score"] > row["away_score"] else (
                    1.0 if row["home_score"] == row["away_score"] else 0.0
                ),
                "_row_id": row["_row_id"],
                "_side": "home",
            }
        )
        long_rows.append(
            {
                "date": row["date"],
                "team": row["away"],
                "goals_for": row["away_score"],
                "goals_against": row["home_score"],
                "points": 3.0 if row["away_score"] > row["home_score"] else (
                    1.0 if row["away_score"] == row["home_score"] else 0.0
                ),
                "_row_id": row["_row_id"],
                "_side": "away",
            }
        )
    long_df = pd.DataFrame(long_rows).sort_values(["team", "date"])

    grp = long_df.groupby("team", group_keys=False)
    long_df["form"] = grp["points"].apply(lambda s: s.shift().rolling(5, min_periods=1).mean())
    long_df["avg_goals_scored"] = grp["goals_for"].apply(
        lambda s: s.shift().rolling(5, min_periods=1).mean()
    )
    long_df["avg_goals_conceded"] = grp["goals_against"].apply(
        lambda s: s.shift().rolling(5, min_periods=1).mean()
    )

    home_feats = long_df[long_df["_side"] == "home"].set_index("_row_id")
    away_feats = long_df[long_df["_side"] == "away"].set_index("_row_id")

    out = pd.DataFrame(index=df.index)
    out["home_form"] = home_feats["form"].reindex(df.index)
    out["home_avg_goals_scored"] = home_feats["avg_goals_scored"].reindex(df.index)
    out["home_avg_goals_conceded"] = home_feats["avg_goals_conceded"].reindex(df.index)
    out["away_form"] = away_feats["form"].reindex(df.index)
    out["away_avg_goals_scored"] = away_feats["avg_goals_scored"].reindex(df.index)
    out["away_avg_goals_conceded"] = away_feats["avg_goals_conceded"].reindex(df.index)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model's feature matrix from a raw historical DataFrame.

    Looks for pre-computed columns first (common in Kaggle datasets that
    already ship ranking/form/xG per row); falls back to computing rolling
    form and goals features from a match log when they're missing.

    Args:
        df: Raw historical matches (train or test split).

    Returns:
        DataFrame containing exactly ``FEATURE_COLUMNS``, aligned to ``df``'s index.
    """
    df = df.copy()
    home_team_col = find_col(df, ["home_team", "home", "team_home"])
    away_team_col = find_col(df, ["away_team", "away", "team_away"])
    if home_team_col:
        df[home_team_col] = df[home_team_col].map(normalize_team_name)
    if away_team_col:
        df[away_team_col] = df[away_team_col].map(normalize_team_name)

    features = pd.DataFrame(index=df.index)

    rank_home_col = find_col(df, ["home_ranking", "home_rank", "home_fifa_rank"])
    rank_away_col = find_col(df, ["away_ranking", "away_rank", "away_fifa_rank"])
    features["home_ranking"] = df[rank_home_col] if rank_home_col else np.nan
    features["away_ranking"] = df[rank_away_col] if rank_away_col else np.nan

    xg_home_col = find_col(df, ["home_xg_avg", "home_xg", "home_expected_goals"])
    xg_away_col = find_col(df, ["away_xg_avg", "away_xg", "away_expected_goals"])
    features["home_xg_avg"] = df[xg_home_col] if xg_home_col else np.nan
    features["away_xg_avg"] = df[xg_away_col] if xg_away_col else np.nan

    form_home_col = find_col(df, ["home_form", "home_recent_form"])
    form_away_col = find_col(df, ["away_form", "away_recent_form"])
    goals_scored_home_col = find_col(df, ["home_avg_goals_scored", "home_avg_goals"])
    goals_scored_away_col = find_col(df, ["away_avg_goals_scored", "away_avg_goals"])
    goals_conceded_home_col = find_col(df, ["home_avg_goals_conceded"])
    goals_conceded_away_col = find_col(df, ["away_avg_goals_conceded"])

    needs_rolling = not all(
        [
            form_home_col,
            form_away_col,
            goals_scored_home_col,
            goals_scored_away_col,
            goals_conceded_home_col,
            goals_conceded_away_col,
        ]
    )
    rolling = _rolling_team_features(df) if needs_rolling else None

    def _pick(explicit_col: str | None, rolling_col: str) -> pd.Series:
        if explicit_col:
            return df[explicit_col]
        if rolling is not None:
            return rolling[rolling_col]
        return pd.Series(np.nan, index=df.index)

    features["home_form"] = _pick(form_home_col, "home_form")
    features["away_form"] = _pick(form_away_col, "away_form")
    features["home_avg_goals_scored"] = _pick(goals_scored_home_col, "home_avg_goals_scored")
    features["away_avg_goals_scored"] = _pick(goals_scored_away_col, "away_avg_goals_scored")
    features["home_avg_goals_conceded"] = _pick(
        goals_conceded_home_col, "home_avg_goals_conceded"
    )
    features["away_avg_goals_conceded"] = _pick(
        goals_conceded_away_col, "away_avg_goals_conceded"
    )

    features["ranking_diff"] = features["home_ranking"] - features["away_ranking"]
    features["is_knockout"] = _derive_is_knockout(df).astype(int)

    for col in FEATURE_COLUMNS:
        if col == "is_knockout":
            continue
        if features[col].isna().all():
            features[col] = 0.0
        else:
            features[col] = features[col].fillna(features[col].median())

    return features[FEATURE_COLUMNS]


def build_team_reference(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame | None,
    live_2026_raw: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a per-team lookup of the most recent known feature values.

    Used by the predictor page to assemble a feature row for a hypothetical
    "Team A vs Team B" matchup chosen by the user, since raw ranking/form/xG
    for each team must come from somewhere. Sources are checked in priority
    order (first match per team wins), so live 2026 form — when available —
    takes precedence over historical proxies.

    Args:
        train_raw: Raw historical training data.
        test_raw: Raw 2026 fixture data (unlabeled), if available.
        live_2026_raw: Raw live-tournament matches, if available. Checked
            first, since real current-tournament form beats a historical proxy.

    Returns:
        DataFrame indexed by team name with ranking/form/goals/xG columns.
    """
    frames = [f for f in (live_2026_raw, test_raw, train_raw) if f is not None]
    records: dict[str, dict[str, float]] = {}

    for raw in frames:
        raw = raw.copy()
        home_col = find_col(raw, ["home_team", "home", "team_home"])
        away_col = find_col(raw, ["away_team", "away", "team_away"])
        if not (home_col and away_col):
            continue
        feats = engineer_features(raw)
        home_names = raw[home_col].map(normalize_team_name)
        away_names = raw[away_col].map(normalize_team_name)

        for idx in raw.index:
            for side, name_series, prefix in (("home", home_names, "home"), ("away", away_names, "away")):
                team = name_series.loc[idx]
                if not team or team in records:
                    continue
                records[team] = {
                    "ranking": feats.loc[idx, f"{prefix}_ranking"],
                    "form": feats.loc[idx, f"{prefix}_form"],
                    "avg_goals_scored": feats.loc[idx, f"{prefix}_avg_goals_scored"],
                    "avg_goals_conceded": feats.loc[idx, f"{prefix}_avg_goals_conceded"],
                    "xg_avg": feats.loc[idx, f"{prefix}_xg_avg"],
                }

    return pd.DataFrame.from_dict(records, orient="index").sort_index()


def evaluate_model(model, X: pd.DataFrame, y: np.ndarray, cv_folds: int) -> dict[str, float]:
    """Run stratified k-fold cross-validation and summarize key metrics.

    Args:
        model: An unfitted sklearn-compatible estimator/pipeline.
        X: Feature matrix.
        y: Integer-encoded target.
        cv_folds: Number of stratified folds.

    Returns:
        Dict with mean accuracy, log-loss, and macro F1 across folds.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "log_loss": "neg_log_loss",
            "f1_macro": "f1_macro",
        },
    )
    return {
        "accuracy": float(np.mean(scores["test_accuracy"])),
        "log_loss": float(-np.mean(scores["test_log_loss"])),
        "f1_macro": float(np.mean(scores["test_f1_macro"])),
    }


def tune_xgboost(X: pd.DataFrame, y: np.ndarray, n_trials: int, cv_folds: int) -> dict:
    """Tune `XGBClassifier` hyperparameters with Optuna to minimize log-loss.

    Args:
        X: Feature matrix.
        y: Integer-encoded target.
        n_trials: Number of Optuna trials.
        cv_folds: Number of stratified CV folds used inside the objective.

    Returns:
        Best hyperparameter dict found by the study.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        losses = []
        for train_idx, val_idx in cv.split(X, y):
            model = XGBClassifier(
                objective="multi:softprob",
                num_class=len(CLASS_LABELS),
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
                **params,
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            proba = model.predict_proba(X.iloc[val_idx])
            losses.append(log_loss(y[val_idx], proba, labels=list(range(len(CLASS_LABELS)))))
        return float(np.mean(losses))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def compute_shap_summary(model: XGBClassifier, X: pd.DataFrame) -> dict[str, float]:
    """Compute mean absolute SHAP value per feature for the tuned XGBoost model.

    Args:
        model: Fitted `XGBClassifier`.
        X: Feature matrix to explain (a sample is used if large).

    Returns:
        Dict mapping feature name to mean |SHAP value| across classes/samples.
    """
    sample = X.sample(min(len(X), 300), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    values = np.array(shap_values)
    if values.ndim == 3:  # (n_samples, n_features, n_classes)
        importance = np.abs(values).mean(axis=(0, 2))
    else:  # (n_samples, n_features)
        importance = np.abs(values).mean(axis=0)
    return dict(zip(X.columns, importance.tolist(), strict=True))


def main() -> None:
    """Run feature engineering, training, tuning, evaluation, and serialization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, help="Optuna trials for XGBoost tuning")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of cross-validation folds")
    args = parser.parse_args()

    if not RAW_DIR.exists():
        sys.exit(
            f"Raw data directory not found: {RAW_DIR}\n"
            "Run `python scripts/download_data.py` first."
        )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_historical()
    target = _derive_target(train_raw)
    if target is None or target.isna().all():
        sys.exit("Could not derive a home_win/draw/away_win target from the training data.")

    valid_mask = target.notna()
    train_raw = train_raw.loc[valid_mask]
    target = target.loc[valid_mask]

    X = engineer_features(train_raw)
    y = target.map({label: i for i, label in enumerate(CLASS_LABELS)}).to_numpy()

    print(f"Training rows: {len(X)} | Features: {list(X.columns)}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        baseline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        baseline_metrics = evaluate_model(baseline, X, y, args.cv_folds)
        print(f"Baseline LogisticRegression: {baseline_metrics}")

        print(f"Tuning XGBoost with Optuna ({args.trials} trials)...")
        best_params = tune_xgboost(X, y, args.trials, args.cv_folds)
        xgb_model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASS_LABELS),
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
            **best_params,
        )
        xgb_metrics = evaluate_model(xgb_model, X, y, args.cv_folds)
        print(f"Tuned XGBoost: {xgb_metrics}")

        best_name = "xgboost" if xgb_metrics["log_loss"] <= baseline_metrics["log_loss"] else "logreg"
        best_model = xgb_model if best_name == "xgboost" else baseline
        best_model.fit(X, y)

        shap_summary = (
            compute_shap_summary(best_model, X) if best_name == "xgboost" else {}
        )

    live_2026_raw = load_live_2026_matches()
    team_reference = build_team_reference(train_raw, test_raw, live_2026_raw)
    team_reference.to_parquet(MODELS_DIR / "team_features.parquet")

    joblib.dump(
        {
            "model": best_model,
            "model_type": best_name,
            "feature_names": FEATURE_COLUMNS,
            "class_labels": CLASS_LABELS,
        },
        MODELS_DIR / "predictor.joblib",
    )

    metrics = {
        "n_training_rows": int(len(X)),
        "best_model": best_name,
        "logistic_regression": baseline_metrics,
        "xgboost": xgb_metrics,
        "xgboost_best_params": best_params,
        "shap_feature_importance": shap_summary,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Best model: {best_name}")
    print(f"Saved model -> {MODELS_DIR / 'predictor.joblib'}")
    print(f"Saved metrics -> {MODELS_DIR / 'metrics.json'}")
    print(f"Saved team reference table -> {MODELS_DIR / 'team_features.parquet'}")


if __name__ == "__main__":
    main()

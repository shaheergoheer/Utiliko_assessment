"""
Utiliko AI Assessment — Task 2 Phase 2A: Lead Conversion Prediction Model
==========================================================================
Trains an XGBoost classifier to predict lead conversion (is_won).

Usage:
    python train_model.py

Outputs (written to task2_implementation/):
    model.json          — trained XGBoost model
    metrics.json        — evaluation metrics
    figures/            — ROC curve, confusion matrix, SHAP summary plot
"""

import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent  # CSVs live one level up
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_OPTUNA_TRIALS = 50
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all four CSVs. Returns (leads, activities, notes, opportunities)."""
    print("Loading data...")
    leads = pd.read_csv(data_dir / "utiliko_leads_5000.csv")
    activities = pd.read_csv(data_dir / "utiliko_activities_5000.csv")
    notes = pd.read_csv(data_dir / "utiliko_notes_5000.csv")
    opportunities = pd.read_csv(data_dir / "utiliko_opportunities_5000.csv")

    print(f"  Leads:         {len(leads):,} rows")
    print(f"  Activities:    {len(activities):,} rows")
    print(f"  Notes:         {len(notes):,} rows")
    print(f"  Opportunities: {len(opportunities):,} rows  ⚠️  EXCLUDED from training (label leakage)")
    return leads, activities, notes, opportunities


# ---------------------------------------------------------------------------
# 2. Feature Engineering — Leads
# ---------------------------------------------------------------------------

STAGE_ORDER = {
    "New": 1,
    "Qualified": 2,
    "Contacted": 3,
    "Proposal": 4,
    "Negotiation": 5,
    "Closed Won": 6,
    "Closed Lost": 6,
}

def engineer_lead_features(leads: pd.DataFrame) -> pd.DataFrame:
    """
    Derive features from the leads table.
    Returns a DataFrame indexed by lead_id with engineered columns.
    Drops identifiers and the target column.
    """
    df = leads.copy()

    # Parse datetime
    df["created_at"] = pd.to_datetime(df["created_at"])
    reference_date = df["created_at"].max()
    df["lead_age_days"] = (reference_date - df["created_at"]).dt.days

    # Log-transform expected_revenue (heavy right skew)
    df["log_expected_revenue"] = np.log1p(df["expected_revenue"])

    # Ordinal encode stage
    df["stage_ordinal"] = df["stage"].map(STAGE_ORDER).fillna(3).astype(int)

    # Activity channel ratios (safe division — add epsilon to avoid /0)
    eps = 1e-6
    df["email_to_activity_ratio"] = df["total_emails"] / (df["total_activities"] + eps)
    df["call_to_activity_ratio"] = df["total_calls"] / (df["total_activities"] + eps)
    df["meeting_to_activity_ratio"] = df["total_meetings"] / (df["total_activities"] + eps)

    # Engagement velocity: activities per day in current stage
    df["activities_per_stage_day"] = df["total_activities"] / (df["stage_age_days"].clip(lower=1))

    return df


# ---------------------------------------------------------------------------
# 3. Feature Engineering — Activities
# ---------------------------------------------------------------------------

def engineer_activity_features(activities: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate activity rows per lead_id.
    Returns a DataFrame with one row per lead_id.
    """
    act = activities.copy()
    act["activity_timestamp"] = pd.to_datetime(act["activity_timestamp"])

    # --- Outcome ratios ---
    outcome_dummies = pd.get_dummies(act["outcome"], prefix="outcome")
    act = pd.concat([act, outcome_dummies], axis=1)

    agg = act.groupby("lead_id").agg(
        act_total_count=("activity_id", "count"),
        avg_activity_duration=("activity_duration_minutes", "mean"),
        max_activity_duration=("activity_duration_minutes", "max"),
        outcome_positive_sum=("outcome_Positive", "sum"),
        outcome_negative_sum=("outcome_Negative", "sum"),
        outcome_neutral_sum=("outcome_Neutral", "sum"),
        first_activity_date=("activity_timestamp", "min"),
        last_activity_date=("activity_timestamp", "max"),
    ).reset_index()

    # Outcome ratios
    eps = 1e-6
    agg["positive_outcome_ratio"] = agg["outcome_positive_sum"] / (agg["act_total_count"] + eps)
    agg["negative_outcome_ratio"] = agg["outcome_negative_sum"] / (agg["act_total_count"] + eps)
    agg["positive_to_negative_ratio"] = agg["outcome_positive_sum"] / (agg["outcome_negative_sum"] + eps)

    # Engagement span (days between first and last activity)
    agg["days_between_first_last_activity"] = (
        agg["last_activity_date"] - agg["first_activity_date"]
    ).dt.days.fillna(0)

    # Per-activity-type outcome rates
    for atype in ["Email", "Call", "Meeting"]:
        subset = act[act["activity_type"] == atype]
        type_agg = subset.groupby("lead_id").agg(
            type_total=("activity_id", "count"),
            type_positive=("outcome_Positive", "sum"),
        ).reset_index()
        type_agg[f"{atype.lower()}_positive_rate"] = (
            type_agg["type_positive"] / (type_agg["type_total"] + eps)
        )
        agg = agg.merge(
            type_agg[["lead_id", f"{atype.lower()}_positive_rate"]],
            on="lead_id",
            how="left",
        )

    # Recent activity (last 30 days relative to latest date in dataset)
    reference_date = act["activity_timestamp"].max()
    cutoff = reference_date - pd.Timedelta(days=30)
    recent = act[act["activity_timestamp"] >= cutoff].copy()

    recent_agg = recent.groupby("lead_id").agg(
        activity_count_last_30d=("activity_id", "count"),
        recent_positive_sum=("outcome_Positive", "sum"),
    ).reset_index()
    recent_agg["recent_activity_positive_rate"] = (
        recent_agg["recent_positive_sum"] / (recent_agg["activity_count_last_30d"] + eps)
    )
    agg = agg.merge(
        recent_agg[["lead_id", "activity_count_last_30d", "recent_activity_positive_rate"]],
        on="lead_id",
        how="left",
    )

    # Activity cadence variance (std of days between consecutive activities)
    def cadence_variance(group):
        dates = group["activity_timestamp"].sort_values()
        if len(dates) < 2:
            return 0.0
        gaps = dates.diff().dt.days.dropna()
        return float(gaps.std()) if len(gaps) > 0 else 0.0

    cadence_df = act.groupby("lead_id").apply(cadence_variance).reset_index()
    cadence_df.columns = ["lead_id", "activity_cadence_variance"]
    agg = agg.merge(cadence_df, on="lead_id", how="left")

    # Fill NaN for leads with no activities in certain categories
    fill_zeros = [
        "email_positive_rate", "call_positive_rate", "meeting_positive_rate",
        "activity_count_last_30d", "recent_activity_positive_rate",
        "activity_cadence_variance",
    ]
    agg[fill_zeros] = agg[fill_zeros].fillna(0)

    return agg


# ---------------------------------------------------------------------------
# 4. Feature Engineering — Notes
# ---------------------------------------------------------------------------

def engineer_note_features(notes: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate note rows per lead_id.
    Returns a DataFrame with one row per lead_id.
    """
    nt = notes.copy()
    nt["created_at"] = pd.to_datetime(nt["created_at"])

    agg = nt.groupby("lead_id").agg(
        note_count=("note_id", "count"),
        avg_sentiment_score=("sentiment_score", "mean"),
        min_sentiment_score=("sentiment_score", "min"),
        max_sentiment_score=("sentiment_score", "max"),
        sentiment_std=("sentiment_score", "std"),
    ).reset_index()

    # Sentiment trend: last note sentiment minus first note sentiment
    def sentiment_trend(group):
        ordered = group.sort_values("created_at")
        if len(ordered) < 2:
            return 0.0
        return float(ordered["sentiment_score"].iloc[-1] - ordered["sentiment_score"].iloc[0])

    trend_df = nt.groupby("lead_id").apply(sentiment_trend).reset_index()
    trend_df.columns = ["lead_id", "sentiment_trend"]
    agg = agg.merge(trend_df, on="lead_id", how="left")

    # Binary flags
    agg["has_negative_note"] = (agg["min_sentiment_score"] < -0.3).astype(int)
    agg["has_positive_note"] = (agg["max_sentiment_score"] > 0.3).astype(int)

    # Fill std NaN (leads with only 1 note)
    agg["sentiment_std"] = agg["sentiment_std"].fillna(0)
    agg["sentiment_trend"] = agg["sentiment_trend"].fillna(0)

    return agg


# ---------------------------------------------------------------------------
# 5. Build Feature Matrix
# ---------------------------------------------------------------------------

CATEGORICAL_COLS = ["source", "industry"]  # stage encoded ordinally, not one-hot

IDENTIFIER_COLS = ["lead_id", "tenant_id", "created_at", "stage", "expected_revenue"]
# stage kept as ordinal (stage_ordinal); expected_revenue kept as log_expected_revenue

ACTIVITY_DROP_COLS = [
    "act_total_count",          # duplicates total_activities from leads
    "outcome_positive_sum",
    "outcome_negative_sum",
    "outcome_neutral_sum",
    "first_activity_date",
    "last_activity_date",
    "recent_positive_sum",
]


def build_feature_matrix(
    leads: pd.DataFrame,
    activities: pd.DataFrame,
    notes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Join all features; return (X, y, feature_names).

    IMPORTANT: opportunities DataFrame is intentionally excluded.
    Only won leads have opportunity records — using it would be perfect label leakage.
    """
    # Engineer features
    leads_feat = engineer_lead_features(leads)
    act_feat = engineer_activity_features(activities)
    note_feat = engineer_note_features(notes)

    # Extract target BEFORE joining (to keep it clean)
    y = leads_feat["is_won"].copy()

    # Left-join activity and note features onto leads
    df = leads_feat.merge(act_feat, on="lead_id", how="left")
    df = df.merge(note_feat, on="lead_id", how="left")

    # Drop identifiers and raw columns replaced by engineered versions
    drop_cols = IDENTIFIER_COLS + ACTIVITY_DROP_COLS + ["is_won"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    # One-hot encode remaining categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)

    # Fill any remaining NaN (leads with zero activities or notes)
    df = df.fillna(0)

    # Assertion: no opportunity-derived columns should be present
    opp_leakage_cols = [c for c in df.columns if "probability" in c.lower() or "opportunity" in c.lower()]
    assert len(opp_leakage_cols) == 0, (
        f"Label leakage detected — opportunity columns present: {opp_leakage_cols}"
    )

    feature_names = df.columns.tolist()
    print(f"\nFeature matrix: {df.shape[0]:,} rows × {df.shape[1]} features")
    return df, y, feature_names


# ---------------------------------------------------------------------------
# 6. Optuna Hyperparameter Search
# ---------------------------------------------------------------------------

def optuna_objective(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


# ---------------------------------------------------------------------------
# 7. Train & Evaluate
# ---------------------------------------------------------------------------

def train_evaluate(X: pd.DataFrame, y: pd.Series) -> tuple[xgb.XGBClassifier, dict]:
    """
    Train XGBoost with Optuna HP search.
    Returns (best_model, metrics_dict).
    """
    print(f"\nSplitting data (80/20 stratified, random_state={RANDOM_STATE})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train):,} samples | Test: {len(X_test):,} samples")
    print(f"  Train win rate: {y_train.mean():.3f} | Test win rate: {y_test.mean():.3f}")

    # Optuna search
    print(f"\nRunning Optuna hyperparameter search ({N_OPTUNA_TRIALS} trials)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(
        lambda trial: optuna_objective(trial, X_train, y_train),
        n_trials=N_OPTUNA_TRIALS,
        show_progress_bar=False,
    )
    best_params = study.best_params
    best_cv_auc = study.best_value
    print(f"  Best CV ROC-AUC: {best_cv_auc:.4f}")
    print(f"  Best params: {best_params}")

    # Final model
    best_params.update({"use_label_encoder": False, "eval_metric": "logloss", "random_state": RANDOM_STATE})
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_train, y_train)

    # Metrics on hold-out test set
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "roc_auc": round(float(roc_auc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "best_cv_roc_auc": round(float(best_cv_auc), 4),
        "best_params": best_params,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "confusion_matrix": cm.tolist(),
    }

    # Store test data as attributes for plotting
    model._X_test = X_test
    model._y_test = y_test
    model._y_pred_proba = y_pred_proba
    model._feature_names = X.columns.tolist()

    return model, metrics


# ---------------------------------------------------------------------------
# 8. Compute Metrics & Generate Plots
# ---------------------------------------------------------------------------

def compute_metrics_and_plots(model: xgb.XGBClassifier, metrics: dict) -> None:
    """Generate and save ROC curve and confusion matrix plots."""
    X_test = model._X_test
    y_test = model._y_test
    y_pred_proba = model._y_pred_proba

    # --- ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"ROC AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Lead Conversion Prediction (XGBoost)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/roc_curve.png")

    # --- Confusion Matrix ---
    y_pred = (y_pred_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Lost (0)", "Won (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — Test Set")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/confusion_matrix.png")


# ---------------------------------------------------------------------------
# 9. SHAP Feature Importance
# ---------------------------------------------------------------------------

def explain_features(model: xgb.XGBClassifier) -> list[dict]:
    """
    Compute SHAP values on test set.
    Returns top-5 features by mean |SHAP| value.
    Saves SHAP summary plot.
    """
    print("\nComputing SHAP values (TreeExplainer)...")
    X_test = model._X_test

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Mean absolute SHAP per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_names = model._feature_names

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    top5 = importance_df.head(5).to_dict("records")

    # SHAP summary plot (beeswarm)
    fig, ax = plt.subplots(figsize=(9, 6))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        max_display=20,
        show=False,
        plot_type="dot",
    )
    plt.title("SHAP Feature Importance — Lead Conversion (Top 20)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/shap_summary.png")

    # Print top-5
    print("\n┌─────────────────────────────────────────────────────────┐")
    print("│  Top 5 Most Influential Features (by mean |SHAP| value) │")
    print("├─────────────────────────────────────────────────────────┤")
    for i, row in enumerate(top5, 1):
        print(f"│  {i}. {row['feature']:<40} {row['mean_abs_shap']:.4f}  │")
    print("└─────────────────────────────────────────────────────────┘")

    return top5


# ---------------------------------------------------------------------------
# 10. Save Artifacts
# ---------------------------------------------------------------------------

def save_artifacts(model: xgb.XGBClassifier, metrics: dict, top5_features: list) -> None:
    """Save model.json and metrics.json to task2_implementation/."""
    model_path = SCRIPT_DIR / "model.json"
    model.save_model(str(model_path))
    print(f"\nSaved: {model_path.name}")

    metrics["top5_features"] = top5_features
    metrics_path = SCRIPT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved: {metrics_path.name}")

    # Also save feature names for inference use
    feature_names_path = SCRIPT_DIR / "feature_names.json"
    with open(feature_names_path, "w") as f:
        json.dump(model._feature_names, f, indent=2)
    print(f"Saved: {feature_names_path.name}")


# ---------------------------------------------------------------------------
# 11. Main
# ---------------------------------------------------------------------------

def print_metrics_table(metrics: dict) -> None:
    print("\n" + "=" * 55)
    print("  MODEL EVALUATION RESULTS (XGBoost — Test Set)")
    print("=" * 55)
    print(f"  ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"  Precision:        {metrics['precision']:.4f}")
    print(f"  Recall:           {metrics['recall']:.4f}")
    print(f"  F1 Score:         {metrics['f1']:.4f}")
    print(f"  CV ROC-AUC (5-fold): {metrics['best_cv_roc_auc']:.4f}")
    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]:4d}  FP={cm[0][1]:4d}")
    print(f"    FN={cm[1][0]:4d}  TP={cm[1][1]:4d}")
    print("=" * 55)


def main():
    print("\n" + "=" * 55)
    print("  Utiliko Lead Conversion Prediction — Training")
    print("=" * 55 + "\n")

    # 1. Load
    leads, activities, notes, opportunities = load_data(DATA_DIR)

    # 2. Build feature matrix
    # NOTE: opportunities is intentionally NOT passed to build_feature_matrix.
    # It is excluded entirely from training due to confirmed label leakage:
    # only won leads (is_won=1) have opportunity records. Using it as a feature
    # would trivially reveal the target, producing artificially perfect metrics.
    X, y, feature_names = build_feature_matrix(leads, activities, notes)

    # 3. Train + tune
    model, metrics = train_evaluate(X, y)

    # 4. Plots
    print("\nGenerating evaluation plots...")
    compute_metrics_and_plots(model, metrics)

    # 5. SHAP
    top5 = explain_features(model)

    # 6. Save
    save_artifacts(model, metrics, top5)

    # 7. Summary
    print_metrics_table(metrics)

    print("\nDone. All artifacts saved to task2_implementation/")


if __name__ == "__main__":
    main()

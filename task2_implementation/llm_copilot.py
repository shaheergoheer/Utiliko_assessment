"""
Utiliko AI Assessment — Task 2 Phase 2B: LLM Sales Copilot
===========================================================
Two-stage lead intelligence:
  Stage 1 — XGBoost model predicts close_probability (fast, deterministic)
  Stage 2 — Claude API enriches with recommendations, reasoning, message draft

Usage:
    python llm_copilot.py               # Demo mode: scores 3 sample leads
    python llm_copilot.py --lead-id <UUID>   # Score a specific lead

Environment:
    Set ANTHROPIC_API_KEY in ../.env or as an environment variable.

Output JSON schema:
    {
        "close_probability": 0.82,
        "risk_level": "Low | Medium | High",
        "recommended_next_action": "...",
        "reasoning_summary": "...",
        "suggested_message": "Hi {{name}}, ..."
    }
"""

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

warnings.filterwarnings("ignore")

# Load .env from project root (one level up from task2_implementation/)
SCRIPT_DIR = Path(__file__).parent
load_dotenv(SCRIPT_DIR.parent / ".env")

DATA_DIR = SCRIPT_DIR.parent
MODEL_PATH = SCRIPT_DIR / "model.json"
FEATURE_NAMES_PATH = SCRIPT_DIR / "feature_names.json"

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")

# ---------------------------------------------------------------------------
# Output Schema (Pydantic)
# ---------------------------------------------------------------------------

class CopilotOutput(BaseModel):
    close_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    recommended_next_action: str
    reasoning_summary: str
    suggested_message: str

    @field_validator("risk_level")
    @classmethod
    def validate_risk_level(cls, v):
        allowed = {"Low", "Medium", "High"}
        if v not in allowed:
            raise ValueError(f"risk_level must be one of {allowed}, got: {v!r}")
        return v

    @field_validator("close_probability")
    @classmethod
    def validate_probability(cls, v):
        return round(float(v), 4)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a senior sales intelligence assistant for Utiliko CRM.
Your role is to analyze a sales lead and provide actionable guidance to the sales team.

You will receive:
- A structured lead context block (stage, profile, engagement metrics, recent notes)
- A close_probability score from a calibrated ML model (XGBoost trained on 5,000 historical leads)

IMPORTANT RULES:
1. Return ONLY a valid JSON object — no markdown, no preamble, no explanation outside JSON.
2. The JSON must have exactly these five fields: close_probability, risk_level, recommended_next_action, reasoning_summary, suggested_message.
3. Use the ML model score as the primary signal for close_probability. You may adjust it by at most ±0.05 based on qualitative signals from the notes and activity patterns.
4. risk_level must be exactly one of: "Low", "Medium", "High"
   - Low: close_probability >= 0.65
   - Medium: 0.40 <= close_probability < 0.65
   - High: close_probability < 0.40
5. recommended_next_action: be specific and concrete (e.g., "Schedule a 30-min ROI-focused demo call within 48 hours" not "follow up").
6. reasoning_summary: 2-3 sentences covering the key factors driving the score. Reference specific data points.
7. suggested_message: a personalized outreach message starting with "Hi {{name}}, ..." using only the context provided. Keep it under 100 words, conversational, and focused on the lead's likely concerns.

Do NOT invent information not present in the lead context."""


USER_PROMPT_TEMPLATE = """<lead_context>
PIPELINE POSITION
  Current Stage:         {stage}
  Days in Current Stage: {stage_age_days}
  Last Activity:         {last_activity_days_ago} days ago

COMPANY PROFILE
  Industry:              {industry}
  Company Size:          {company_size} employees
  Expected Deal Revenue: ${expected_revenue:,.0f}
  Lead Source:           {source}

ENGAGEMENT SUMMARY
  Total Activities:      {total_activities}
    Emails:              {total_emails}
    Calls:               {total_calls}
    Meetings:            {total_meetings}
  Activities (Last 30d): {activity_count_last_30d}
  Engagement Velocity:   {activities_per_stage_day:.2f} activities/stage-day

ACTIVITY QUALITY
  Positive Outcome Rate: {positive_outcome_ratio:.0%}
  Negative Outcome Rate: {negative_outcome_ratio:.0%}
  Recent Positive Rate:  {recent_activity_positive_rate:.0%}

SENTIMENT SIGNALS
  Avg Sentiment Score:   {avg_sentiment_score:.3f}  (range: -1.0 to +1.0)
  Sentiment Trend:       {sentiment_trend_label}
  Has Strongly Negative Note: {has_negative_note_label}
  Has Strongly Positive Note: {has_positive_note_label}

RECENT NOTES (verbatim):
{notes_text}

ML MODEL SCORE
  Close Probability (XGBoost): {model_score:.4f}
  (Primary signal — adjust by ≤ ±0.05 based on qualitative context above)
</lead_context>

Analyze this lead and return the structured JSON assessment."""


# ---------------------------------------------------------------------------
# Data Loaders & Feature Builders
# ---------------------------------------------------------------------------

def load_all_data(data_dir: Path) -> tuple:
    """Load all CSVs once; return as tuple for reuse across multiple leads."""
    leads = pd.read_csv(data_dir / "utiliko_leads_5000.csv")
    activities = pd.read_csv(data_dir / "utiliko_activities_5000.csv")
    notes = pd.read_csv(data_dir / "utiliko_notes_5000.csv")
    activities["activity_timestamp"] = pd.to_datetime(activities["activity_timestamp"])
    notes["created_at"] = pd.to_datetime(notes["created_at"])
    leads["created_at"] = pd.to_datetime(leads["created_at"])
    return leads, activities, notes


def get_lead_row(leads: pd.DataFrame, lead_id: str) -> dict:
    row = leads[leads["lead_id"] == lead_id]
    if row.empty:
        raise ValueError(f"Lead not found: {lead_id}")
    return row.iloc[0].to_dict()


def get_activity_summary(activities: pd.DataFrame, lead_id: str) -> dict:
    """Compute per-lead activity aggregates for the LLM prompt."""
    act = activities[activities["lead_id"] == lead_id].copy()
    if act.empty:
        return {
            "activity_count_last_30d": 0,
            "positive_outcome_ratio": 0.0,
            "negative_outcome_ratio": 0.0,
            "recent_activity_positive_rate": 0.0,
        }

    eps = 1e-6
    total = len(act)
    pos = (act["outcome"] == "Positive").sum()
    neg = (act["outcome"] == "Negative").sum()

    ref = act["activity_timestamp"].max()
    cutoff = ref - pd.Timedelta(days=30)
    recent = act[act["activity_timestamp"] >= cutoff]
    recent_pos = (recent["outcome"] == "Positive").sum()

    return {
        "activity_count_last_30d": int(len(recent)),
        "positive_outcome_ratio": float(pos / (total + eps)),
        "negative_outcome_ratio": float(neg / (total + eps)),
        "recent_activity_positive_rate": float(recent_pos / (len(recent) + eps)),
    }


def get_note_summary(notes: pd.DataFrame, lead_id: str) -> dict:
    """Compute per-lead note aggregates and retrieve recent note texts."""
    nt = notes[notes["lead_id"] == lead_id].sort_values("created_at")
    if nt.empty:
        return {
            "avg_sentiment_score": 0.0,
            "min_sentiment_score": 0.0,
            "max_sentiment_score": 0.0,
            "sentiment_trend": 0.0,
            "has_negative_note": 0,
            "has_positive_note": 0,
            "note_texts": [],
        }

    sentiments = nt["sentiment_score"]
    trend = 0.0
    if len(nt) >= 2:
        trend = float(sentiments.iloc[-1] - sentiments.iloc[0])

    # Return last 3 notes (most recent and relevant for LLM context)
    recent_notes = nt.tail(3)["note_text"].tolist()

    return {
        "avg_sentiment_score": float(sentiments.mean()),
        "min_sentiment_score": float(sentiments.min()),
        "max_sentiment_score": float(sentiments.max()),
        "sentiment_trend": float(trend),
        "has_negative_note": int(sentiments.min() < -0.3),
        "has_positive_note": int(sentiments.max() > 0.3),
        "note_texts": recent_notes,
    }


# ---------------------------------------------------------------------------
# Feature Vector Builder (for XGBoost inference)
# ---------------------------------------------------------------------------

STAGE_ORDER = {
    "New": 1, "Qualified": 2, "Contacted": 3,
    "Proposal": 4, "Negotiation": 5, "Closed Won": 6, "Closed Lost": 6,
}


def build_inference_features(
    lead: dict,
    act_summary: dict,
    note_summary: dict,
    all_leads: pd.DataFrame,
    all_activities: pd.DataFrame,
    all_notes: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Build a single-row DataFrame matching the training feature schema.
    Uses the same engineering logic as train_model.py.
    """
    # To match one-hot encoding exactly, we need the full datasets.
    # We rebuild the full feature matrix and select the lead's row.
    # This is the safest approach to avoid column mismatch at inference.
    from train_model import build_feature_matrix

    X, y, _ = build_feature_matrix(all_leads, all_activities, all_notes)

    # Find this lead's index in the leads DataFrame
    lead_idx = all_leads[all_leads["lead_id"] == lead["lead_id"]].index
    if len(lead_idx) == 0:
        raise ValueError(f"Lead {lead['lead_id']} not found in dataset")

    # The feature matrix rows correspond to leads DataFrame row order
    lead_position = all_leads.index.get_loc(lead_idx[0])
    row = X.iloc[[lead_position]]

    # Ensure column alignment with saved model
    missing = set(feature_names) - set(row.columns)
    extra = set(row.columns) - set(feature_names)
    for col in missing:
        row[col] = 0
    row = row[feature_names]

    return row


# ---------------------------------------------------------------------------
# SalesCopilot
# ---------------------------------------------------------------------------

class SalesCopilot:
    """
    Two-stage Sales Copilot:
      1. XGBoost model → close_probability score
      2. Claude API → structured recommendations + personalized message
    """

    def __init__(self, model_path: Path = MODEL_PATH, api_key: Optional[str] = None):
        # Load XGBoost model
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run train_model.py first to generate model.json"
            )
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(model_path))

        # Load feature names (saved during training)
        if not FEATURE_NAMES_PATH.exists():
            raise FileNotFoundError(
                f"feature_names.json not found. Run train_model.py first."
            )
        with open(FEATURE_NAMES_PATH) as f:
            self.feature_names = json.load(f)

        # Anthropic client
        resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not resolved_key or resolved_key == "your_anthropic_api_key_here":
            print(
                "\n⚠️  WARNING: ANTHROPIC_API_KEY not set or is placeholder.\n"
                "   The LLM copilot will run in FALLBACK MODE (model score only).\n"
                "   Set ANTHROPIC_API_KEY in .env to enable full Claude integration.\n"
            )
            self.client = None
        else:
            import anthropic
            self.client = anthropic.Anthropic(api_key=resolved_key)

    def _score_lead(self, feature_row: pd.DataFrame) -> float:
        """Run XGBoost inference and return close_probability."""
        proba = self.model.predict_proba(feature_row)[:, 1]
        return float(proba[0])

    def _build_prompt(
        self,
        lead: dict,
        act_summary: dict,
        note_summary: dict,
        activities_per_stage_day: float,
        model_score: float,
    ) -> str:
        """Assemble the user prompt with lead context."""
        notes_text = "\n".join(
            f"  - \"{t}\"" for t in note_summary["note_texts"]
        ) or "  (no notes available)"

        sentiment_trend = note_summary["sentiment_trend"]
        if sentiment_trend > 0.1:
            sentiment_trend_label = f"Improving (+{sentiment_trend:.2f})"
        elif sentiment_trend < -0.1:
            sentiment_trend_label = f"Declining ({sentiment_trend:.2f})"
        else:
            sentiment_trend_label = f"Stable ({sentiment_trend:.2f})"

        return USER_PROMPT_TEMPLATE.format(
            stage=lead.get("stage", "Unknown"),
            stage_age_days=int(lead.get("stage_age_days", 0)),
            last_activity_days_ago=int(lead.get("last_activity_days_ago", 0)),
            industry=lead.get("industry", "Unknown"),
            company_size=int(lead.get("company_size", 0)),
            expected_revenue=float(lead.get("expected_revenue", 0)),
            source=lead.get("source", "Unknown"),
            total_activities=int(lead.get("total_activities", 0)),
            total_emails=int(lead.get("total_emails", 0)),
            total_calls=int(lead.get("total_calls", 0)),
            total_meetings=int(lead.get("total_meetings", 0)),
            activity_count_last_30d=act_summary.get("activity_count_last_30d", 0),
            activities_per_stage_day=activities_per_stage_day,
            positive_outcome_ratio=act_summary.get("positive_outcome_ratio", 0.0),
            negative_outcome_ratio=act_summary.get("negative_outcome_ratio", 0.0),
            recent_activity_positive_rate=act_summary.get("recent_activity_positive_rate", 0.0),
            avg_sentiment_score=note_summary.get("avg_sentiment_score", 0.0),
            sentiment_trend_label=sentiment_trend_label,
            has_negative_note_label="Yes" if note_summary.get("has_negative_note") else "No",
            has_positive_note_label="Yes" if note_summary.get("has_positive_note") else "No",
            notes_text=notes_text,
            model_score=model_score,
        )

    def _fallback_response(self, model_score: float) -> dict:
        """
        Rule-based fallback when Claude API is unavailable.
        Returns a minimal but valid JSON response.
        """
        if model_score >= 0.65:
            risk = "Low"
            action = "Maintain engagement momentum — schedule next touchpoint within 3 days."
        elif model_score >= 0.40:
            risk = "Medium"
            action = "Re-engage with a value-focused touchpoint (case study, ROI analysis)."
        else:
            risk = "High"
            action = "Escalate to senior AE for re-qualification or mark for nurture sequence."

        return {
            "close_probability": round(model_score, 4),
            "risk_level": risk,
            "recommended_next_action": action,
            "reasoning_summary": (
                f"ML model close probability: {model_score:.2%}. "
                "LLM enrichment unavailable (Claude API key not configured). "
                "Risk level derived from probability thresholds."
            ),
            "suggested_message": (
                "Hi {{name}}, I wanted to follow up and see how things are going. "
                "Would you be open to a quick call this week to discuss how we can help?"
            ),
        }

    def predict(
        self,
        lead_id: str,
        all_leads: pd.DataFrame,
        all_activities: pd.DataFrame,
        all_notes: pd.DataFrame,
    ) -> dict:
        """
        Full copilot prediction for a single lead.

        Args:
            lead_id: UUID of the lead to score
            all_leads, all_activities, all_notes: full DataFrames from CSV

        Returns:
            dict matching CopilotOutput schema
        """
        # Fetch lead data
        lead = get_lead_row(all_leads, lead_id)
        act_summary = get_activity_summary(all_activities, lead_id)
        note_summary = get_note_summary(all_notes, lead_id)

        # Compute activities_per_stage_day
        stage_age = max(int(lead.get("stage_age_days", 1)), 1)
        total_act = int(lead.get("total_activities", 0))
        activities_per_stage_day = total_act / stage_age

        # Stage 1: XGBoost score
        feature_row = build_inference_features(
            lead, act_summary, note_summary,
            all_leads, all_activities, all_notes,
            self.feature_names,
        )
        model_score = self._score_lead(feature_row)

        # Stage 2: Claude enrichment
        if self.client is None:
            return self._fallback_response(model_score)

        import anthropic

        prompt = self._build_prompt(lead, act_summary, note_summary, activities_per_stage_day, model_score)

        try:
            response = self.client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=1024,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw_text = response.content[0].text.strip()

            # Strip markdown code fences if present
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
                raw_text = raw_text.strip()

            # Validate with Pydantic
            output = CopilotOutput.model_validate_json(raw_text)
            return output.model_dump()

        except anthropic.APIError as e:
            print(f"  ⚠️  Claude API error: {e}. Falling back to model-only response.")
            return self._fallback_response(model_score)
        except Exception as e:
            print(f"  ⚠️  JSON parse/validation error: {e}. Falling back to model-only response.")
            return self._fallback_response(model_score)


# ---------------------------------------------------------------------------
# Demo / CLI
# ---------------------------------------------------------------------------

def pick_demo_leads(leads: pd.DataFrame) -> list[str]:
    """
    Select 3 representative leads for demo:
      1. Won lead with high probability (should score high)
      2. Won lead with lower activity (edge case)
      3. Lost lead (should score low)
    """
    won = leads[leads["is_won"] == 1]
    lost = leads[leads["is_won"] == 0]

    # Won, high engagement
    lead1 = won.sort_values("total_activities", ascending=False).iloc[0]["lead_id"]
    # Won, older (more stage_age_days)
    lead2 = won.sort_values("stage_age_days", ascending=False).iloc[10]["lead_id"]
    # Lost, low engagement
    lead3 = lost.sort_values("total_activities", ascending=True).iloc[0]["lead_id"]

    return [lead1, lead2, lead3]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Utiliko LLM Sales Copilot")
    parser.add_argument("--lead-id", type=str, help="UUID of a specific lead to score")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Utiliko LLM Sales Copilot")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    leads, activities, notes = load_all_data(DATA_DIR)
    print(f"  Loaded {len(leads):,} leads")

    # Init copilot
    print("Loading model...")
    copilot = SalesCopilot()

    # Determine which leads to demo
    if args.lead_id:
        lead_ids = [args.lead_id]
    else:
        lead_ids = pick_demo_leads(leads)
        print(f"\nDemo mode — scoring 3 representative leads:")

    for i, lead_id in enumerate(lead_ids, 1):
        # Show lead context for reference
        lead_row = leads[leads["lead_id"] == lead_id].iloc[0]
        actual = "WON" if lead_row["is_won"] == 1 else "LOST"
        print(f"\n{'─' * 60}")
        print(f"Lead {i}/{len(lead_ids)} — {lead_id}")
        print(f"  Actual outcome:  {actual}")
        print(f"  Stage:           {lead_row['stage']}")
        print(f"  Industry:        {lead_row['industry']}")
        print(f"  Revenue:         ${lead_row['expected_revenue']:,.0f}")
        print(f"  Total Activities:{int(lead_row['total_activities'])}")

        print("\n  Generating copilot assessment...")
        result = copilot.predict(lead_id, leads, activities, notes)

        print("\n  COPILOT OUTPUT:")
        print("  " + json.dumps(result, indent=4).replace("\n", "\n  "))

    print(f"\n{'═' * 60}")
    print("Done.")


if __name__ == "__main__":
    main()

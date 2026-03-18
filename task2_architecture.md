# Task 2 — AI Lead Intelligence & Deal Prediction: Architecture Document

**Version:** 1.0 | **Author:** AI Engineer Assessment | **Date:** 2026-03-18

---

## Overview

This document describes the production architecture for a **Lead Conversion Prediction** system and **LLM Sales Copilot** module within Utiliko CRM. The system combines a gradient-boosted ML model (XGBoost) for precise probability scoring with Claude (Anthropic) for context-aware sales recommendations — deployed on GCP with full multi-tenant data isolation.

---

## 1. End-to-End ML Pipeline

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGESTION LAYER                             │
│                                                                     │
│  CRM PostgreSQL ──► Cloud Dataflow (ETL) ──► Cloud Storage (raw)   │
│  (leads, activities,    (batch, nightly)      (data lake, versioned)│
│   notes, tickets)                                                   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         FEATURE PIPELINE                            │
│                                                                     │
│  Cloud Dataform / dbt on BigQuery                                   │
│  ├── Lead features (stage, revenue, source, industry, age)          │
│  ├── Activity aggregates (outcome ratios, cadence, recency)         │
│  ├── Note features (avg/min/max sentiment, trend, flags)            │
│  └── Derived ratios (email_ratio, call_ratio, meeting_ratio)        │
│                                                                     │
│  Output: BigQuery table  `features.lead_feature_store`             │
│  Online:  Vertex AI Feature Store (low-latency serving, <10ms)     │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         TRAINING PIPELINE                           │
│                                                                     │
│  Vertex AI Pipelines (Kubeflow-based, orchestrated)                │
│  ├── Step 1: Data validation (Great Expectations)                   │
│  ├── Step 2: Feature matrix assembly + train/test split             │
│  ├── Step 3: XGBoost training with Optuna HP search (50 trials)    │
│  ├── Step 4: SHAP feature importance computation                    │
│  ├── Step 5: Metrics evaluation (ROC-AUC, precision, recall, F1)   │
│  └── Step 6: Model registration if metrics pass thresholds         │
│                                                                     │
│  Tracking: Vertex AI Experiments (metrics, params, artifacts)      │
│  Container: Custom Docker image in Artifact Registry                │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         MODEL REGISTRY                              │
│                                                                     │
│  Vertex AI Model Registry                                           │
│  ├── model-v1 (champion)   ◄── 100% production traffic             │
│  ├── model-v2 (challenger) ◄── 10% traffic (A/B test)              │
│  └── metadata: training_date, ROC-AUC, feature_list, data_version  │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
┌───────────────────────────┐   ┌──────────────────────────────────┐
│   REAL-TIME INFERENCE     │   │     BATCH INFERENCE               │
│                           │   │                                   │
│  Vertex AI Endpoint       │   │  Cloud Scheduler (nightly 2am)   │
│  (REST API, <100ms p99)   │   │  → Vertex AI Batch Prediction     │
│  Triggered by:            │   │  → Scores all active leads        │
│  - Lead stage change      │   │  → Output → BigQuery              │
│  - CRM UI "Score Lead"    │   │    `scores.lead_scores`           │
│    button                 │   │  → Synced to CRM dashboard        │
└───────────────┬───────────┘   └──────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         LLM COPILOT LAYER                           │
│                                                                     │
│  Cloud Run: llm-copilot-api                                         │
│  Input: {lead_features, model_score, recent_notes, activity_summary}│
│  LLM: Claude API (claude-3-5-sonnet) via Anthropic SDK              │
│  Output: structured JSON                                            │
│  {                                                                  │
│    "close_probability": 0.82,                                       │
│    "risk_level": "Medium",                                          │
│    "recommended_next_action": "...",                                │
│    "reasoning_summary": "...",                                      │
│    "suggested_message": "Hi {{name}}..."                            │
│  }                                                                  │
│                                                                     │
│  Validation: Pydantic schema enforced before returning to caller    │
│  Fallback: If Claude unavailable, return model_score + rule-based  │
│            risk tier (Low/Medium/High) with no recommendation text  │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         MONITORING LAYER                            │
│                                                                     │
│  Vertex AI Model Monitoring                                         │
│  ├── Feature drift: daily KS test vs training distribution          │
│  ├── Prediction drift: weekly mean score trend                      │
│  └── Alerts: PSI > 0.2 on any top-10 feature → trigger retraining  │
│                                                                     │
│  Cloud Monitoring dashboards: latency p50/p99, error rate, volume   │
│  Cloud Logging: every inference call + LLM API call logged          │
│  BigQuery: score history table for trend analysis                   │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

**Why XGBoost over deep learning?**
At 5,000 training samples, gradient boosting dominates neural networks. XGBoost provides native SHAP integration for explainability, trains in seconds, and is battle-tested on tabular CRM data. A neural network at this scale would overfit without extensive regularization.

**Why separate ML scoring from LLM recommendations?**
The ML model provides a precise, reproducible probability number (same input → same output, auditable). The LLM provides qualitative reasoning and natural language recommendations. Separating concerns means: (a) the probability score is stable and defensible, (b) LLM costs are bounded (only called on demand, not for every lead), (c) if the LLM API is unavailable, scoring still works.

**Why Vertex AI over self-managed MLflow?**
Vertex AI provides managed training, model registry, feature store, and monitoring in a single GCP-native stack — reducing operational overhead. The tradeoff is vendor lock-in, accepted in exchange for reduced engineering burden.

---

## 2. LLM Integration Approach

### Two-Stage Architecture

```
Stage 1: Quantitative Scoring (XGBoost)
  Input:  ~35 engineered numerical features
  Output: close_probability (float, 0-1)
  Latency: <50ms | Cost: negligible | Deterministic: yes

Stage 2: Qualitative Enrichment (Claude API)
  Input:  model score + lead narrative context
  Output: structured JSON with reasoning + recommended action + message draft
  Latency: ~1-2s | Cost: ~$0.003/call | Deterministic: no (temperature=0, but LLM)
```

### Prompt Engineering Strategy

**System Prompt:** Constrains Claude to return only valid JSON matching the exact schema. Instructs Claude to treat the model score as the primary signal and adjust close_probability by at most ±0.05 based on qualitative signals. This prevents hallucinated probabilities while allowing contextual refinement.

**User Prompt:** Supplies a `<lead_context>` XML block containing:
- Lead profile (industry, company_size, source, expected_revenue)
- CRM pipeline position (stage, stage_age_days)
- Engagement metrics (total_activities, last_activity_days_ago, activity type breakdown)
- Activity quality (positive/negative outcome ratios, recent 30-day activity count)
- Sentiment signals (average sentiment, trend direction, any strongly negative notes)
- ML model score (explicitly labeled as primary signal)

**Why XML tags in prompts?** Claude processes structured XML context more reliably than raw text, reducing hallucination risk on field values.

**Temperature = 0:** Maximizes output consistency. The recommended action and suggested message will vary slightly with context but remain deterministic for identical inputs.

**Output Validation:** Pydantic `BaseModel` validates the JSON response before it leaves the copilot service. Any schema violation triggers the fallback path (model-score-only response), ensuring the CRM UI never receives malformed data.

### LLM Call Lifecycle
```
1. CRM API request → llm-copilot-api (Cloud Run)
2. Validate JWT, extract tenant_id, lead_id
3. Fetch lead features from Vertex AI Feature Store
4. Run XGBoost inference (Vertex AI Endpoint)
5. Fetch recent note texts + activity summary from BigQuery
6. Construct prompt (system + user with lead_context block)
7. Call anthropic.messages.create(model="claude-3-5-sonnet-20241022", temperature=0)
8. Parse + validate JSON response with Pydantic
9. Write audit log entry (lead_id, model_version, response_hash, timestamp)
10. Return structured JSON to CRM UI
```

---

## 3. Multi-Tenant Data Privacy

### Principles

**Tenant ID is never a model feature.** Including `tenant_id` as an ML feature would allow the model to learn tenant-specific patterns, meaning predictions for one tenant could be influenced by another tenant's data distribution. The model learns only tenant-blind representations (industry, stage, source, activity ratios).

**Data isolation at every layer:**

| Layer | Isolation Mechanism |
|---|---|
| BigQuery | Row-level security via authorized views; each view has a mandatory `WHERE tenant_id = SESSION_USER()` predicate |
| Feature pipeline | All ETL jobs are parameterized by `tenant_id`; cross-tenant queries are architecturally impossible |
| Vertex AI Feature Store | Feature reads are keyed by `entity_id = lead_id`; the API service validates that `lead.tenant_id == jwt.tenant_id` before serving |
| LLM prompts | Note texts and activity narratives are fetched with `WHERE lead_id IN (SELECT lead_id FROM leads WHERE tenant_id = $tenant_id)` — tenant-scoped query |
| Audit logs | Include `tenant_id` for every entry; log access is restricted to that tenant's admin users |

### Cross-Tenant Leakage Prevention
- Automated integration test in CI: assert that querying with `tenant_id=A` returns zero rows with `lead.tenant_id=B`
- API gateway validates JWT `tenant_id` claim before any downstream call
- Cloud SQL uses separate schemas per tenant (optional for large deployments) or shared schema with enforced RLS

### LLM Privacy Controls
- Note texts (potentially sensitive) are passed in-memory only — never stored in logs or databases in raw form
- LLM prompts are audited by hash (SHA-256 of the prompt), not full content
- Anthropic's commercial API does not train on customer data (documented in Anthropic's usage policies)
- Option for enterprise deployments: use Claude via GCP Vertex AI (keeps data within GCP boundary)

### Data at Rest
- BigQuery: encrypted by default (Google-managed keys); CMEK available for compliance-sensitive tenants
- Cloud Storage: CSEK for raw data exports
- Cloud SQL: encrypted at rest, TLS in transit, private IP only (no public endpoint)

---

## 4. GCP Deployment Architecture

### Full Service Map

```
┌─────────────────────────── GCP Project ──────────────────────────────┐
│                                                                       │
│  ┌─────────────┐    ┌──────────────────┐    ┌─────────────────────┐  │
│  │  Cloud      │    │   BigQuery        │    │  Vertex AI          │  │
│  │  Storage    │    │  ├─ raw_data      │    │  ├─ Pipelines       │  │
│  │  (raw CSVs, │───►│  ├─ feature_store │    │  ├─ Experiments     │  │
│  │   artifacts)│    │  ├─ lead_scores   │    │  ├─ Model Registry  │  │
│  └─────────────┘    │  └─ audit_logs    │    │  ├─ Endpoints       │  │
│                     └──────────────────┘    │  ├─ Batch Prediction │  │
│                              │              │  └─ Feature Store    │  │
│                              │              └─────────────────────┘  │
│  ┌─────────────┐             │                        │              │
│  │  Cloud      │             │                        │              │
│  │  Dataflow   │─────────────┘                        │              │
│  │  (ETL jobs) │                                      │              │
│  └─────────────┘                                      │              │
│                                                       │              │
│  ┌──────────────────────────────────────────────┐    │              │
│  │  Cloud Run: llm-copilot-api                  │◄───┘              │
│  │  - Anthropic Claude API calls                 │                   │
│  │  - Feature assembly                           │                   │
│  │  - Response validation (Pydantic)             │                   │
│  │  - Audit logging                              │                   │
│  └──────────────────────────────────────────────┘                   │
│                                                                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐   │
│  │  Cloud       │  │  Secret      │  │  Cloud Monitoring +       │   │
│  │  Scheduler   │  │  Manager     │  │  Cloud Logging            │   │
│  │  (nightly    │  │  (API keys)  │  │  (dashboards, alerting)   │   │
│  │   scoring)   │  │              │  │                            │   │
│  └──────────────┘  └──────────────┘  └──────────────────────────┘   │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐    │
│  │  Artifact Registry (Docker images for training + serving)    │    │
│  └──────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────┘
```

### Service Sizing (Initial)

| Service | Config | Rationale |
|---|---|---|
| Cloud Run (copilot) | min=1, max=10, 1 vCPU, 2GB RAM | LLM calls are I/O bound; horizontal scaling handles burst |
| Vertex AI Endpoint | 1 n1-standard-2 node, auto-scale | XGBoost inference is CPU-bound, <50ms per call |
| Vertex AI Batch Prediction | n1-standard-4, 4 workers | Nightly job on 5K-100K leads, completes in minutes |
| Cloud SQL | db-n1-standard-2, 50GB SSD | Moderate read/write for execution tracking |
| BigQuery | On-demand pricing | Feature store + scoring results; no reserved slots needed initially |

---

## 5. Key Tradeoffs and Decisions

| Decision | Chosen | Alternative | Reason |
|---|---|---|---|
| ML Framework | XGBoost | Neural net, LogReg | Best accuracy/explainability at 5K rows tabular data |
| LLM | Claude (Anthropic) | GPT-4, Gemini | Structured output reliability, strong instruction following |
| Feature store | Vertex AI Feature Store | Redis | Managed, consistent between training and serving |
| Batch vs real-time | Both | Batch-only | Real-time for interactive use; batch for dashboard scores |
| Multi-tenant model | Shared model | Per-tenant models | Per-tenant needs much more data per tenant; shared generalizes better |
| Opportunities table | Excluded from training | Include | Confirmed label leakage: only won leads have records |

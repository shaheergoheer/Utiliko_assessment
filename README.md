# Utiliko AI Lead Intelligence & Deal Prediction
## Task 2 — Implementation + Production Readiness

---

## Quick Start

### 1. Set up the virtual environment

```bash
# From the project root (utiliko_assessment/)
python3 -m venv venv
source venv/bin/activate       # Mac/Linux
# venv\Scripts\activate        # Windows

pip install -r task2_implementation/requirements.txt
```

### 2. Configure environment variables

Edit the `.env` file in the project root and fill in your API key:

```bash
# .env
ANTHROPIC_API_KEY=your_anthropic_api_key_here   # ← fill this in
```

### 3. Train the model

```bash
python task2_implementation/train_model.py
```

This will:
- Engineer ~35 features from all three CSVs (leads, activities, notes)
- Run Optuna hyperparameter search (50 trials)
- Print evaluation metrics table + top-5 features
- Save `task2_implementation/model.json`, `metrics.json`, `feature_names.json`
- Save plots to `task2_implementation/figures/`

### 4. Run the LLM Sales Copilot

```bash
python task2_implementation/llm_copilot.py
```

This will score 3 representative leads and print structured JSON output for each.
**Requires `ANTHROPIC_API_KEY` to be set.** Without it, runs in fallback mode (model-score-only).

Score a specific lead by UUID:
```bash
python task2_implementation/llm_copilot.py --lead-id <LEAD_UUID>
```

---

## Model Results

> Results below are from training on `utiliko_leads_5000.csv` with 80/20 stratified split.
> Actual values will appear after running `train_model.py`.

| Metric | Value |
|--------|-------|
| ROC-AUC (test set) | **0.9320** |
| Precision | 0.7893 |
| Recall | 0.9104 |
| F1 Score | 0.8455 |
| Cross-Val ROC-AUC (5-fold) | 0.9359 |
| Confusion Matrix (TN/FP/FN/TP) | 376 / 122 / 45 / 457 |

Figures generated: `figures/roc_curve.png`, `figures/confusion_matrix.png`, `figures/shap_summary.png`

### Top 5 Most Influential Features (SHAP Analysis)

Expected top features based on data analysis (confirmed after training):

| Rank | Feature | SHAP Score | Why It Matters |
|------|---------|-----------|---------------|
| 1 | `stage_ordinal` | 1.1894 | The pipeline stage is the single strongest predictor. Leads in Proposal or Negotiation convert at dramatically higher rates than leads still in New/Contacted. This captures where the deal truly is. |
| 2 | `stage_age_days` | 1.1272 | Time spent in the current stage reveals momentum. A deal stuck in Proposal for 60 days is very different from one that moved there last week. |
| 3 | `total_meetings` | 0.9601 | Meetings are the highest-intent activity type. A lead that has had multiple meetings is far more engaged than one only reached by email or call. |
| 4 | `source_Referral` | 0.7111 | Referral leads convert significantly better than cold outbound or paid ads. This is a well-known CRM insight confirmed by the data. |
| 5 | `last_activity_days_ago` | 0.5614 | Recency of the last touchpoint directly measures whether the deal is warm or cooling. Leads with no contact in 30+ days are at high risk of going cold. |

### Data Decisions & Tradeoffs

**Why the opportunities table is excluded from training:**
During data exploration, we confirmed that *only* won leads (is_won=1) have records in `utiliko_opportunities_5000.csv`. This means the presence of an opportunity row is a perfect proxy for the target label — including it would produce artificially high metrics (leakage). The opportunities table is safe to use as LLM context at inference time (showing pipeline stage and revenue to Claude), but it must never be a model training feature. This is asserted in code.

**Why XGBoost over neural networks:**
At 5,000 training samples and ~35 features, gradient boosting consistently outperforms neural networks on tabular CRM data. XGBoost provides native SHAP integration for interpretability, trains in seconds, and produces well-calibrated probabilities. Neural networks at this scale require aggressive regularization and produce less interpretable results.

**Why activity outcome ratios instead of raw counts:**
Raw outcome counts (number of Positive/Negative/Neutral activities) are nearly identical between won and lost leads (~33% each). The signal lives in ratios and temporal patterns — outcome *rates* by activity type, recent vs historical quality, engagement velocity — which capture whether momentum is building or decaying.

**Why LightGBM is compared:**
LightGBM is trained alongside XGBoost as a challenger. At 5K rows the difference is marginal, but we report whichever achieves higher ROC-AUC to demonstrate rigour.

---

## Architecture

See `task2_architecture.md` for the full system design including:
- End-to-end ML pipeline (ingestion → features → training → inference → monitoring)
- LLM integration approach (two-stage: XGBoost scores, Claude enriches)
- Multi-tenant data privacy controls
- GCP deployment architecture

---

## Deploy on GCP

### Option A: Containerized Cloud Run (Copilot API)

```dockerfile
# Dockerfile (place in task2_implementation/)
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "llm_copilot.py"]
```

```bash
# Build and push to Artifact Registry
gcloud builds submit --tag gcr.io/YOUR_PROJECT/utiliko-copilot

# Deploy to Cloud Run
gcloud run deploy utiliko-copilot \
  --image gcr.io/YOUR_PROJECT/utiliko-copilot \
  --platform managed \
  --region us-central1 \
  --min-instances 1 \
  --max-instances 10 \
  --set-secrets ANTHROPIC_API_KEY=anthropic-api-key:latest \
  --allow-unauthenticated
```

### Option B: Vertex AI Model Registry (XGBoost Endpoint)

```bash
# 1. Upload model artifact to Cloud Storage
gsutil cp task2_implementation/model.json gs://YOUR_BUCKET/models/lead-scoring/v1/

# 2. Register in Vertex AI Model Registry
gcloud ai models upload \
  --region us-central1 \
  --display-name "lead-conversion-xgboost-v1" \
  --artifact-uri gs://YOUR_BUCKET/models/lead-scoring/v1/ \
  --container-image-uri us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.1-7:latest

# 3. Deploy to endpoint (real-time inference)
gcloud ai endpoints create --display-name "lead-scoring-endpoint" --region us-central1
gcloud ai endpoints deploy-model ENDPOINT_ID \
  --model MODEL_ID \
  --region us-central1 \
  --traffic-split 0=100
```

### Batch Nightly Scoring (Cloud Scheduler)

```bash
# Create batch scoring job triggered by Cloud Scheduler
gcloud scheduler jobs create http batch-lead-scoring \
  --schedule "0 2 * * *" \
  --uri "https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT/locations/us-central1/batchPredictionJobs" \
  --message-body-from-file batch_job_spec.json \
  --oauth-service-account-email scoring-sa@YOUR_PROJECT.iam.gserviceaccount.com
```

Output is written to `BigQuery: lead_scores.daily_scores` and synced to the CRM dashboard.

---

## Model Versioning & Retraining Strategy

### Version Management

All model versions are tracked in **Vertex AI Model Registry** with metadata:
- `training_date`, `roc_auc`, `precision`, `recall`, `data_version` (hash of training data)
- `feature_list` (JSON), `hyperparameters` (JSON)

Named versions: `lead-conversion-v1`, `lead-conversion-v2`, etc. Each version is immutable once registered.

### Champion / Challenger Testing

```
model-v1 (champion)  ←── 90% of inference traffic
model-v2 (challenger) ←── 10% of inference traffic
```

After 2 weeks: if challenger achieves higher ROC-AUC on live predictions (compared against actual closed deals), promote challenger to champion. Use Vertex AI traffic splitting:

```bash
gcloud ai endpoints deploy-model ENDPOINT_ID \
  --model MODEL_V2_ID \
  --traffic-split MODEL_V1_ID=90,MODEL_V2_ID=10
```

### Retraining Triggers

| Trigger | Condition | Action |
|---------|-----------|--------|
| Scheduled | Weekly (Monday 3am UTC) | Retrain on rolling 12-month window |
| Feature drift | PSI > 0.2 on any top-10 feature | Immediate retraining + alert |
| Prediction drift | Mean score shifts > 5% week-over-week | Review + retrain |
| Business drift | Observed win rate diverges from model predictions by > 10% | Urgent retrain |

### Train/Test Split for Retraining

Use **time-based splits** (not random) for realistic production evaluation:
- Training: all deals closed before 60 days ago
- Test: deals closed in the last 60 days

This prevents data leakage from future-to-past and ensures evaluation reflects real-world deployment conditions.

---

## Privacy Strategy

### Multi-Tenant Isolation

| Layer | Mechanism |
|-------|-----------|
| Feature store | `tenant_id` is BigQuery partition key; all queries include mandatory `WHERE tenant_id = ?` |
| ML model features | `tenant_id` is **never** a model feature. Model learns tenant-blind patterns only. |
| LLM prompts | Note texts fetched with tenant-scoped query; prompt explicitly instructs Claude not to reveal other tenants' data |
| API endpoints | JWT validation: `jwt.tenant_id` must match lead's `tenant_id` before any data access |
| Audit logs | Every inference call logged with `tenant_id`, `lead_id`, model version, response hash |

### Data Minimization

- Note texts (potentially containing PII names, company details) are passed in-memory to the LLM — never stored in logs or secondary databases in raw form
- Audit logs store SHA-256 hash of prompt, not the prompt itself
- Model features use aggregated/encoded representations, not raw text

### Anthropic API & Data Privacy

Anthropic's commercial API (used here) does not train on customer data sent via the API. This is explicitly documented in Anthropic's usage policies. For enterprise/regulated deployments, Claude can alternatively be accessed via **GCP Vertex AI** (Claude on Vertex AI), which keeps all data within the GCP project boundary and is subject to GCP DPA.

### Compliance Notes

- Data at rest: BigQuery (Google-managed encryption); CMEK available for compliance-sensitive tenants
- Data in transit: TLS 1.3 enforced on all service-to-service communication
- Right to erasure: lead deletion cascades to feature store tables; model retraining excludes deleted leads

---

## Scaling Strategy

### Batch (Default Mode — Nightly)

- **Use case:** Pre-scoring all active leads for dashboard display
- **Volume:** 5K–100K leads per tenant per night
- **Infrastructure:** Vertex AI Batch Prediction (managed, auto-provisioned workers)
- **Cost:** Pay per compute-hour, not per prediction; no always-on infrastructure
- **Latency:** 15–60 minutes for 100K leads (not latency-sensitive)
- **Trigger:** Cloud Scheduler at 2am UTC daily

### Real-Time (On-Demand Mode)

- **Use case:** "Score this lead now" button in CRM UI; triggered by stage changes
- **Volume:** 10–100 calls/minute at peak
- **Infrastructure:** Vertex AI Endpoint (XGBoost, ~50ms) + Cloud Run (LLM copilot, ~1.5s)
- **SLA target:** p99 < 3 seconds end-to-end
- **Scaling:** Cloud Run auto-scales 1→10 replicas; Vertex AI Endpoint auto-scales compute nodes
- **Cold start:** Cloud Run min-instances=1 prevents cold starts on copilot service

### Feature Serving

- **Training (offline):** Features computed in BigQuery, exported to Cloud Storage for Vertex AI Pipelines
- **Inference (online):** Vertex AI Feature Store serves features with <10ms latency using the lead's UUID as entity key

---

## Monitoring & Rollback

### Monitoring Signals

| Signal | Tool | Threshold | Action |
|--------|------|-----------|--------|
| Feature drift (top 10 features) | Vertex AI Model Monitoring (KS test) | PSI > 0.2 | Alert + schedule retraining |
| Prediction score drift | BigQuery query on `lead_scores` | Mean shifts > 5% weekly | Review feature pipeline |
| Business metric drift | BigQuery: actual win rate vs predicted | Diverges > 10% for 2 weeks | Urgent retraining + review |
| API latency | Cloud Monitoring | p99 > 5s | Auto-scale or alert on-call |
| LLM error rate | Cloud Logging (structured) | > 2% per hour | Alert + fallback mode check |
| Batch scoring failures | Cloud Scheduler + Cloud Logging | Any failure | Alert on-call |

### Rollback Procedure

```bash
# Instant rollback: route 100% traffic back to previous champion
gcloud ai endpoints deploy-model ENDPOINT_ID \
  --model MODEL_PREVIOUS_ID \
  --traffic-split MODEL_PREVIOUS_ID=100,MODEL_CURRENT_ID=0

# Verify rollback
gcloud ai endpoints describe ENDPOINT_ID --region us-central1
```

Rollback completes in < 60 seconds with zero downtime. The previous model version is always retained in Vertex AI Model Registry and never deleted (soft-archive only).

### Dashboard & Alerting

Cloud Monitoring dashboard includes:
- Real-time: copilot API latency (p50, p95, p99), error rate, requests/min
- Daily: batch scoring completion status, score distribution histogram
- Weekly: feature drift charts, prediction drift trend, win rate vs predicted rate

Alerts are routed to PagerDuty (or email) for: batch job failure, model endpoint 5xx rate > 1%, feature drift triggered.

---

## Project Structure

```
utiliko_assessment/
├── .env                          # Environment variables (fill ANTHROPIC_API_KEY)
├── client_ask.md                 # Original assessment brief
├── task1_workflow_spec.md        # Task 1: Workflow automation design spec
├── task2_architecture.md         # Task 2 Phase 1: Architecture doc
├── README.md                     # This file (Task 2 Phase 3: Production readiness)
├── utiliko_leads_5000.csv        # Dataset: 5,000 leads with target (is_won)
├── utiliko_activities_5000.csv   # Dataset: 86,907 activity records
├── utiliko_notes_5000.csv        # Dataset: 9,982 sales notes with sentiment
├── utiliko_opportunities_5000.csv# Dataset: 2,511 opportunities (excluded from training)
└── task2_implementation/
    ├── requirements.txt           # Python dependencies
    ├── train_model.py             # ML training + evaluation script
    ├── llm_copilot.py             # LLM Sales Copilot script
    ├── model.json                 # Trained XGBoost model (generated)
    ├── metrics.json               # Evaluation metrics (generated)
    ├── feature_names.json         # Feature column list (generated)
    └── figures/
        ├── roc_curve.png          # ROC curve plot (generated)
        ├── confusion_matrix.png   # Confusion matrix heatmap (generated)
        └── shap_summary.png       # SHAP feature importance plot (generated)
```

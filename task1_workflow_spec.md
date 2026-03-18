# Task 1 — AI Automation inside Utiliko: Workflow Builder Spec

**Version:** 1.0 | **Author:** AI Engineer Assessment | **Date:** 2026-03-18

---

## Overview

This document specifies the design of a production-grade workflow automation engine for Utiliko CRM. The system enables sales and operations teams to automate multi-step actions across Sales, Projects, and Tickets modules — replacing manual follow-up sequences with configurable, trigger-driven workflows.

**Reference Example Flow (Sales):**
> Lead Created → Change Stage to "Contacted" → Create Task "Connect on LinkedIn" (Day 1) → Send personalized email via LLM (Day 3) → Create Task "Call lead" (Day 5) → Enroll in Agoge sequence

---

## 1. Workflow Builder UX

### Design Approach
A **visual node-canvas builder** (drag-and-drop) with four node types: Triggers, Conditions, Actions, and Delays. Workflows are directed acyclic graphs (DAGs). Each node is connected by edges; condition nodes produce branching edges (true/false paths).

```
[Trigger] → [Condition] → [Action] → [Delay] → [Action]
                    ↓ (false)
                 [Action]
```

### Node Types

#### Triggers (Entry Points)
Every workflow starts with exactly one trigger. Available triggers:

| Trigger | Payload |
|---|---|
| Lead Created | lead_id, source, industry, tenant_id |
| Lead Stage Changed | lead_id, old_stage, new_stage, tenant_id |
| Deal Won / Deal Lost | lead_id, revenue, stage, tenant_id |
| Task Overdue | task_id, lead_id, assigned_to, tenant_id |
| Email Opened | lead_id, email_template_id, tenant_id |
| Form Submitted | lead_id, form_id, tenant_id |
| Manual Trigger | lead_id, triggered_by_user_id, tenant_id |

#### Condition Nodes (Branching Logic)
Evaluates predicates against the lead context. Supports AND/OR groups. Produces a `true` edge and a `false` edge.

Supported operators: `equals`, `not_equals`, `greater_than`, `less_than`, `contains`, `is_in_list`, `is_empty`, `is_not_empty`

Supported fields: `stage`, `source`, `industry`, `company_size`, `expected_revenue`, `total_activities`, `last_activity_days_ago`, `stage_age_days`, `assigned_to`, and any custom lead field.

Example condition: `company_size > 50 AND industry IN ["SaaS", "FinTech"]`

#### Action Nodes (Side Effects)
Discrete, idempotent operations performed by the system:

| Action | Parameters |
|---|---|
| `CREATE_TASK` | title, description, assignee (user or role), due_in_days |
| `SEND_EMAIL` | template_id, personalization_mode (static \| llm_enhanced) |
| `CHANGE_STAGE` | target_stage |
| `ENROLL_SEQUENCE` | sequence_id (e.g., "Agoge") |
| `ASSIGN_OWNER` | user_id or round_robin_group_id |
| `WEBHOOK` | url, method, payload_template, headers |
| `ADD_NOTE` | note_text (supports `{{lead.name}}` variable substitution) |

**LLM-Enhanced Emails:** When `personalization_mode = llm_enhanced`, the system calls the Claude API with lead context (industry, stage, recent activities, notes sentiment) to personalize the email body before sending. The template provides the structure; LLM fills in the personalized narrative.

#### Delay Nodes
Pause execution until a specified time condition is met.

| Mode | Example |
|---|---|
| Relative delay | Wait 3 days |
| Business-hours delay | Wait 3 business days (skip weekends/holidays) |
| Absolute datetime | Send at 9:00 AM in lead's timezone |

Delays are implemented as scheduled Cloud Tasks messages (see §3). Execution is paused and resumed — not blocked.

### UX Safety Features
- **Cycle detection:** Builder prevents cycles at save time via graph traversal
- **Dead-end warnings:** Flags action nodes with no outgoing edges (end of workflow — expected) vs unreachable nodes (bug)
- **Dry-run mode:** Simulate a workflow against a test lead without executing real actions
- **Version diff:** Compare current draft vs last published version before activating

---

## 2. Data Model

All tables are scoped to `tenant_id`. All deletes are soft (status = `archived`).

### Core Entities

```sql
-- Workflow definition (the template)
Workflow {
  id            UUID PRIMARY KEY
  tenant_id     UUID NOT NULL          -- tenant isolation
  name          VARCHAR(255) NOT NULL
  description   TEXT
  status        ENUM('draft', 'active', 'paused', 'archived') DEFAULT 'draft'
  trigger_type  VARCHAR(64) NOT NULL   -- e.g., 'lead_created'
  trigger_config JSONB                 -- filter conditions on the trigger itself
  created_by    UUID                   -- user_id
  updated_at    TIMESTAMP
  version       INTEGER DEFAULT 1
  INDEX (tenant_id, status)
}

-- Individual nodes within a workflow (DAG vertices)
WorkflowNode {
  id            UUID PRIMARY KEY
  workflow_id   UUID REFERENCES Workflow(id)
  node_type     ENUM('trigger', 'condition', 'action', 'delay')
  config        JSONB NOT NULL         -- type-specific config (action params, condition rules, delay spec)
  position_x    INTEGER                -- canvas position for UI
  position_y    INTEGER
}

-- Edges connecting nodes (DAG edges)
WorkflowEdge {
  id                UUID PRIMARY KEY
  workflow_id       UUID REFERENCES Workflow(id)
  source_node_id    UUID REFERENCES WorkflowNode(id)
  target_node_id    UUID REFERENCES WorkflowNode(id)
  condition_branch  ENUM('true', 'false', NULL)  -- NULL = unconditional
}

-- One execution instance per lead per workflow trigger
WorkflowExecution {
  id               UUID PRIMARY KEY
  workflow_id      UUID REFERENCES Workflow(id)
  tenant_id        UUID NOT NULL
  lead_id          UUID NOT NULL
  trigger_event_id UUID                         -- idempotency: one execution per event
  status           ENUM('running', 'completed', 'failed', 'paused', 'cancelled')
  current_node_id  UUID REFERENCES WorkflowNode(id)
  context          JSONB                        -- live lead data snapshot at trigger time
  started_at       TIMESTAMP
  completed_at     TIMESTAMP
  UNIQUE (workflow_id, trigger_event_id)        -- prevent duplicate executions
  INDEX (tenant_id, lead_id, status)
}

-- One row per node attempt within an execution
WorkflowExecutionStep {
  id              UUID PRIMARY KEY
  execution_id    UUID REFERENCES WorkflowExecution(id)
  node_id         UUID REFERENCES WorkflowNode(id)
  status          ENUM('pending', 'success', 'failed', 'skipped')
  retry_count     INTEGER DEFAULT 0
  started_at      TIMESTAMP
  completed_at    TIMESTAMP
  input_context   JSONB                        -- context at node entry
  output_context  JSONB                        -- context mutations (e.g., new stage)
  error_message   TEXT
}

-- Immutable audit trail
WorkflowAuditLog {
  id           UUID PRIMARY KEY
  workflow_id  UUID
  execution_id UUID
  actor_type   ENUM('system', 'user')
  actor_id     UUID                            -- user_id or service account
  event_type   VARCHAR(64)                     -- e.g., 'node_entered', 'action_executed', 'execution_failed'
  event_data   JSONB                           -- full context snapshot
  created_at   TIMESTAMP DEFAULT NOW()
  INDEX (workflow_id, created_at)
  INDEX (execution_id)
}
```

---

## 3. Execution Architecture

### Flow Diagram

```
CRM Event (Lead Created, Stage Changed, etc.)
        |
        v
  [Cloud Pub/Sub]  ←─ topic: "crm-events"
        |
        v
  [Trigger Service — Cloud Run]
    • Subscribes to crm-events
    • Looks up active workflows matching (tenant_id + trigger_type)
    • Evaluates trigger_config filters
    • Creates WorkflowExecution record
    • Publishes task to Cloud Tasks queue
        |
        v
  [Cloud Tasks Queue: "workflow-executor"]
        |
        v
  [Executor Service — Cloud Run]
    • Dequeues task: { execution_id, node_id, idempotency_key }
    • Validates tenant_id from JWT payload
    • Loads WorkflowExecution context from Cloud SQL
    • Evaluates current node:
        → Condition node: evaluate predicates, follow true/false edge
        → Action node:    dispatch to action handler, write ExecutionStep
        → Delay node:     compute scheduleTime, re-enqueue to Cloud Tasks, set status=paused, RETURN
        → Terminal node:  set status=completed
    • Writes WorkflowExecutionStep + AuditLog entry
    • Enqueues next node task (immediate, scheduleTime=now)
```

### Retry Strategy
Cloud Tasks automatically retries on HTTP 5xx responses from the Executor.

| Attempt | Backoff |
|---|---|
| 1st retry | 60 seconds |
| 2nd retry | 5 minutes |
| 3rd retry | 30 minutes |
| After 3rd failure | Mark execution `failed`, emit `workflow.execution.failed` event, alert via Cloud Monitoring |

### Idempotency
Every Cloud Tasks message carries an `idempotency_key = sha256(execution_id + node_id + attempt_number)`. Before processing, the Executor checks if a `WorkflowExecutionStep` with `status=success` already exists for this `(execution_id, node_id)`. If yes: skip processing, return HTTP 200 immediately. This makes all action handlers safe to retry.

Action handlers (e.g., email send, task create) also receive the `idempotency_key` and pass it downstream so external services can deduplicate.

### Audit Logging
Every state transition writes to `WorkflowAuditLog`:
- Node entered
- Condition evaluated (with branch taken)
- Action dispatched + outcome
- Delay scheduled
- Retry attempted (with error)
- Execution completed / failed

Logs are also streamed to **Cloud Logging** with structured JSON for observability dashboards.

---

## 4. RBAC and Safety Controls

### Permission Roles

| Role | Capabilities |
|---|---|
| `WORKFLOW_VIEWER` | Read workflow definitions and execution history |
| `WORKFLOW_EDITOR` | Create and edit draft workflows |
| `WORKFLOW_PUBLISHER` | Activate/pause/archive workflows; can trigger dry-runs |
| `WORKFLOW_ADMIN` | Full control including deleting audit logs, managing limits |

Only `WORKFLOW_PUBLISHER` and above can activate a workflow. Drafts can be freely edited with no production impact.

Action-level permissions are enforced separately: the `SEND_EMAIL` action requires the executing user's account to have email-send permission in the CRM; `ASSIGN_OWNER` requires user management access.

### Safety Limits (Per Tenant)

| Limit | Value | Reason |
|---|---|---|
| Max active workflows | 50 | Prevents resource exhaustion |
| Max nodes per workflow | 100 | Prevents runaway graphs |
| Max executions per lead per workflow per 24h | 10 | Prevents spam loops |
| Max email sends per tenant per hour | Configurable (default: 500) | Respects ESP rate limits |
| Max webhook calls per workflow per hour | 100 | Prevents external API abuse |

### Tenant Isolation
- Every database query includes `WHERE tenant_id = $tenant_id` enforced at the ORM/query builder level — never passed from user input directly
- Cloud Tasks payloads include `tenant_id` encrypted in the JWT; the Executor validates the token before any DB access
- Cross-tenant execution is structurally impossible: Executor rejects any payload where `jwt.tenant_id ≠ db.execution.tenant_id`

### Additional Controls
- Soft delete only — workflows are archived, never dropped from DB
- Loop prevention: if a trigger fires for a lead that already has a `running` execution for the same workflow, the new event is deduplicated (using `UNIQUE(workflow_id, trigger_event_id)`)
- All API endpoints require authentication + authorization middleware; CSRF tokens on UI mutations

---

## 5. GCP Implementation

### Recommended Services

| GCP Service | Role |
|---|---|
| **Cloud Pub/Sub** | Ingest CRM events; fan-out to multiple subscriber services (workflows, analytics, webhooks) |
| **Cloud Tasks** | Schedule and execute workflow steps; handles retries, rate limiting, and delay scheduling via `scheduleTime` |
| **Cloud Run** | Stateless Trigger Service and Executor Service; auto-scales to zero, handles traffic bursts |
| **Cloud SQL (PostgreSQL)** | Persistent storage for workflow definitions, executions, steps, and audit logs |
| **Secret Manager** | Store email provider API keys, webhook secrets, LLM API keys |
| **Cloud Logging** | Structured execution logs; query execution history by lead_id or workflow_id |
| **Cloud Monitoring** | Alerting on: executor error rate >1%, execution queue depth >1000, step failure rate by workflow |
| **VPC Service Controls** | Network-level tenant isolation for sensitive deployments |
| **Artifact Registry** | Docker images for Trigger Service and Executor Service |

### Deployment Architecture

```
                    ┌─────────────────────────────────────┐
                    │           GCP Project               │
                    │                                     │
 CRM Backend ──────>│  Cloud Pub/Sub (crm-events topic)  │
                    │           │                         │
                    │           v                         │
                    │  Cloud Run: Trigger Service         │
                    │    (min-instances: 1)               │
                    │           │                         │
                    │           v                         │
                    │  Cloud Tasks Queue                  │
                    │    (workflow-executor)              │
                    │           │                         │
                    │           v                         │
                    │  Cloud Run: Executor Service        │
                    │    (min-instances: 1, max: 20)      │
                    │           │                         │
                    │     ┌─────┴──────┐                  │
                    │     v            v                   │
                    │  Cloud SQL   Secret Manager         │
                    │ (PostgreSQL)                        │
                    │                                     │
                    │  Cloud Logging + Cloud Monitoring   │
                    └─────────────────────────────────────┘
```

### Infrastructure as Code
All services are provisioned via Terraform or Cloud Deployment Manager. Each Cloud Run service is deployed from a versioned Docker image stored in Artifact Registry. Blue-green deployments via Cloud Run traffic splitting ensure zero-downtime updates.

---

## Summary

This design delivers a production-grade workflow automation engine that is:
- **Scalable:** Cloud Run auto-scales; Cloud Tasks handles burst queuing
- **Reliable:** Idempotent execution, automatic retries, full audit trail
- **Secure:** Tenant-isolated, RBAC-enforced, soft-delete only
- **Extensible:** Adding new action types requires only a new handler class — no changes to the orchestration engine
- **Observable:** Every step logged to Cloud Logging; dashboards and alerting via Cloud Monitoring

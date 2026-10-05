# HemoScan LabOS backend (Stage 3)

Multi-user API and inference worker around the existing Twin Brain pipeline
and Canonical Case Bundle. It adds workflow — accounts, roles, a queue, a case
database and evidence delivery — and changes nothing about how a result is
produced.

> **The Consensus Engine owns the Green/Yellow/Red status.** No endpoint in
> this API can write it. See [`docs/product/intended_use.md`](../product/intended_use.md).

---

## Architecture

```text
Command Center (frontend, Stage 5)
        │  HTTPS + JWT
        ▼
FastAPI  ──────────────►  PostgreSQL   (cases, users, reviews, audit)
   │                          ▲
   │  enqueue                 │  state of truth
   ▼                          │
 Redis  ───────────────►  GPU Worker  ──►  MinIO / S3 (HemoVault artifacts)
                              │
                              ├─ PyTorch brain #0–#6  on cuda:0
                              ├─ Keras brain #8–#14   on CPU
                              ├─ Deterministic Consensus Engine
                              └─ Canonical Case Bundle v1
```

### Why the worker is not in Docker

Infrastructure runs in containers; the API and the worker run natively on the
Windows host. That is a deliberate split, not a shortcut:

- TensorFlow dropped native-Windows GPU support after 2.10, which is why the
  Keras brain already runs on CPU. Containerising it changes nothing.
- CUDA passthrough into Docker Desktop needs WSL2 plus the NVIDIA container
  toolkit, and adds a memory layer on a 4 GB GTX 1650 that is already tight.
- A heavy model load inside uvicorn would stall every HTTP request, so the
  worker is a separate process regardless of packaging.

### Concurrency is one, on purpose

The pipeline runs PyTorch on the GPU, releases the CUDA cache, then runs Keras
on CPU. A second concurrent pass would put TensorFlow and PyTorch in
contention over the same VRAM. Scale out by adding worker **hosts**, not
threads: `_claim` uses `SELECT … FOR UPDATE SKIP LOCKED`, so several machines
can share one queue safely today.

---

## First run

### 1. Infrastructure

Requires Docker Desktop (not currently installed on this machine).

```powershell
Copy-Item .env.example .env
docker compose -f deploy/docker-compose.yml up -d
docker compose -f deploy/docker-compose.yml ps
```

This starts PostgreSQL (5432), Redis (6379) and MinIO (9000, console 9001) and
creates a versioned `hemovault` bucket.

### 2. Dependencies

Install into the same environment as the ML stack — the worker imports the
Twin Brain pipeline in-process:

```powershell
.\.venv-1\Scripts\python.exe -m pip install -r requirements-backend.txt
```

### 3. Schema and first account

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m alembic upgrade head
.\.venv-1\Scripts\python.exe scripts\bootstrap_backend.py --email admin@lab.local
```

The bootstrap prompts for a password (minimum 12 characters). Creating the
first administrator is a local command rather than an endpoint, so the API
never ships an unauthenticated user-creation route.

### 4. Run

Two terminals:

```powershell
# API
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m uvicorn hemoscan_backend.api.main:app --reload --port 8000
```

```powershell
# GPU worker
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m hemoscan_backend.worker
```

Interactive documentation: <http://localhost:8000/docs>

---

## Endpoints

| Method | Path | Permission | Purpose |
|---|---|---|---|
| `POST` | `/api/auth/login` | — | Access + refresh tokens |
| `POST` | `/api/auth/refresh` | — | Renew an access token |
| `GET` | `/api/auth/me` | authenticated | Current user and permissions |
| `POST` | `/api/auth/users` | `user:manage` | Create a colleague |
| `POST` | `/api/cases` | `case:create` | Upload a smear, queue an analysis |
| `GET` | `/api/cases` | `case:read` | List, filter by colour or lifecycle |
| `GET` | `/api/cases/{case_id}` | `case:read` | Case detail, analyses, reviews |
| `POST` | `/api/cases/{case_id}/analyses` | `analysis:run` | Re-run Twin Brain |
| `GET` | `/api/cases/{case_id}/bundle` | `bundle:read` | Sealed Case Bundle JSON |
| `GET` | `/api/cases/{case_id}/artifacts/{id}` | `artifact:read` | Image, crop or report |
| `POST` | `/api/cases/{case_id}/reviews` | `review:submit` | Append a clinical decision |
| `GET` | `/api/health` | — | Dependency probe |

### Upload

```powershell
curl.exe -X POST http://localhost:8000/api/cases `
  -H "Authorization: Bearer $TOKEN" `
  -F "image=@C:\path\to\smear.jpg" `
  -F "sample_id=LAB-2026-00122" `
  -F "patient_pseudonym=PT-2D7A" `
  -F "microscope_id=MIC-01"
```

Then poll `GET /api/cases/{case_id}` until the analysis reaches `completed`.

---

## Roles

| Role | Can | Cannot |
|---|---|---|
| `lab_tech` | Upload, see own cases, read evidence | Review, see others' cases |
| `hematologist` | Everything above for all cases, plus review and close | Manage users |
| `lab_director` | As hematologist, plus Lab Radar and ML metrics | Manage users |
| `ml_engineer` | Read cases and bundles, technical metrics | Review, download artifacts |
| `admin` | Manage users, read cases, read audit | **Review or close a case** |
| `auditor` | Read cases, bundles and audit log | Any write |

Administration deliberately carries no clinical authority: managing accounts
must not come with the right to sign off a Red case.

---

## Safety invariants

Enforced in code and covered by [`tests/backend/`](../../tests/backend):

1. **No permission exists** that writes a consensus status, a model score or a
   threshold. That is not a restricted action — the system does not offer it.
2. **No route** ends in `/status` or `/consensus` with a mutating method.
3. A review that rejects a signal **closes the workflow but leaves the colour
   Red**.
4. Human reviews and audit entries are **append-only**; there is no `PUT`,
   `PATCH` or `DELETE` for either.
5. Each review **snapshots** the consensus colour and bundle SHA-256 it
   addressed, so a later re-analysis cannot misrepresent a signed decision.
6. A `Red` case cannot be closed without one of the approved clinical
   decisions, and only a clinician may record one.
7. An invisible case returns **404, not 403**, so the API is not a case-ID
   oracle.
8. A refresh token presented as an access token is rejected.
9. Wrong password and unknown account return an identical response.

Run them:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m pytest tests/backend -q
```

The suite runs on in-memory SQLite with a fake store and queue: no Docker, no
PostgreSQL and no GPU required.

---

## Data handling

- Patients exist only as pseudonyms; `validate_pseudonym` rejects values
  containing spaces, which blocks the obvious mistake of pasting a name.
- Uploaded images are fully decoded at intake, so a truncated file fails with
  a message the technician can act on instead of two minutes later inside the
  worker.
- The sealed bundle is stored both on disk and in PostgreSQL (`JSONB`), and
  its artifacts are mirrored to MinIO. If object storage is unreachable, the
  artifact endpoint falls back to the worker's local copy — the bundle hash
  still proves integrity.
- No patient data is sent to any external service. LLM agents are Stage 6 and
  require the policy in `intended_use.md` §12 first.

---

## Not yet built

Stage 3 covers the API, the queue, the database and the worker. Still open:

- Lab Radar aggregation endpoints (`lab_radar:read` exists, no route yet).
- Audit log read endpoints (`audit:read` exists, no route yet).
- The Command Center frontend (Stage 5).
- LLM agents and the Clinical Board (Stage 6) — deliberately last, so agents
  never explain unstable data.

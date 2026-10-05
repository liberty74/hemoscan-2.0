# HemoVault — security and data model (Stage 4)

HemoVault is the protected store for laboratory cases: who may see what, what
happens when a model raises a critical signal, how corrections reach a future
training set, and when patient material stops being kept.

> The Consensus Engine owns the Green/Yellow/Red status. Nothing in this
> document changes that. Alerts, tasks and corrections are *consequences* of a
> sealed result, never inputs to it.

---

## What is a table, and what deliberately is not

`steps.md` Этап 4 lists 25 tables. Several of them are intentionally absent,
and the reason matters more than the count.

### Relational tables

| Table | Holds |
|---|---|
| `organizations` | Tenant, retention policy |
| `users` | Account, role, MFA enrolment |
| `patients` | Pseudonym only — no name, no birth date, no MRN |
| `cases` | Smear, sample and microscope IDs, CBC context, lifecycle, retention state |
| `analyses` | One Twin Brain run: state, governance hashes, timings |
| `case_bundle_revisions` | Sealed bundle, hash-chained, stored as `JSONB` |
| `human_reviews` | Clinician decisions, append-only |
| `alerts` | Critical or warning signals raised by the worker |
| `tasks` | Work the laboratory owes a case |
| `feedback_labels` | Per-cell corrections queued for Active Learning |
| `audit_log` | Append-only trail |

### Covered by the Case Bundle — not duplicated

`model_runs`, `detections`, `cell_predictions`, `supervisor_reports`,
`consensus_reports` and `model_registry` are **not** relational tables.

They already live inside the sealed, hash-chained Case Bundle. Copying them
into tables would create a second source of truth for the same clinical fact,
and the two would eventually disagree — which is precisely what the Stage 2
integrity chain exists to prevent. The bundle is stored as `JSONB`, so it is
queryable without being duplicated.

### Folded into existing tables

`samples`, `source_images` and `clinical_context` are columns on `cases`: one
case is one smear with one optional CBC today. `roles` is an enum plus the
permission matrix in `security/rbac.py`; a table would add a join and no
capability until roles become tenant-configurable.

### Later stages

`workflows` (Workflow Builder), `datasets` / `dataset_versions` (controlled
retraining) and `agent_runs` / `agent_opinions` (the LLM board) belong to
stages that have not started.

---

## Multi-factor authentication

Mandatory for every role that can adjudicate a model signal or administer the
platform: `hematologist`, `lab_director`, `admin`. A stolen password must not
be enough to dismiss a critical ALL-like alert.

```text
POST /api/auth/login
   ├─ role needs MFA, not enrolled  →  {"mfa": "enrollment_required", "mfa_token": ...}
   ├─ MFA active                    →  {"mfa": "code_required",       "mfa_token": ...}
   └─ otherwise                     →  {"mfa": "complete", "tokens": {...}}

POST /api/auth/mfa/enroll     → TOTP secret, otpauth:// URI, 10 recovery codes
POST /api/auth/mfa/activate   → confirms the code works, enables MFA, signs in
POST /api/auth/mfa/verify     → completes a login (TOTP code or recovery code)
POST /api/auth/mfa/reset/{id} → admin clears a lost device
```

Properties worth knowing:

- **`tokens` is null until the second factor is satisfied.** A password alone
  never produces a working session for those roles.
- **The challenge token is not an access token.** It is a separate JWT type
  with its own purpose claim; presenting it as a bearer credential fails.
- **TOTP codes cannot be replayed.** The last accepted counter is stored, so a
  code observed over someone's shoulder is dead the moment it is used — even
  inside its own 30-second window.
- **Recovery codes are Argon2 hashes**, single use, and removed as consumed.
- **The MFA gate is checked on every request**, not only at login. When an
  admin resets a clinician's device, tokens already in circulation stop
  working immediately.
- **Resetting MFA is audited loudly**, including the target's email and role:
  it is the single most useful action for an attacker holding an admin
  account.

---

## Roles

| Role | MFA | Sees cases | Alerts | Tasks | Reviews | Feedback | Audit | Admin |
|---|---|---|---|---|---|---|---|---|
| `lab_tech` | optional | own | read | read, claim | — | — | — | — |
| `hematologist` | **required** | all | read, ack | full | submit, close | validate | — | — |
| `lab_director` | **required** | all | read, ack | full | submit, close | validate, export | — | retention |
| `ml_engineer` | optional | all | — | — | — | read, export | — | — |
| `admin` | **required** | all | read | read | — | — | read | users, retention |
| `auditor` | optional | all | read | read | — | read | read | — |

Two invariants are asserted in tests rather than left to convention:

1. Every role that can close a case requires MFA.
2. Every role that can acknowledge an alert can also submit the review that
   justifies closing it — visibility never implies authority.

---

## Alerts and tasks

Raised by the worker, inside the same transaction that publishes the bundle,
so a Yellow or Red case can never become visible without the work it obliges.

| Consensus | Alert | Task | Due |
|---|---|---|---|
| `Green` | none | none | — |
| `Yellow` | warning | manual review | 48 h |
| `Red` | critical | critical review | 4 h |
| `NoResult` | critical | repeat smear | 4 h |

- **No API route creates an alert.** Only the worker does, and only from a
  sealed consensus result.
- **Acknowledging is not resolving.** `POST /api/alerts/{id}/acknowledge`
  records that a human has seen the alert. Resolution happens only when a
  review is submitted, and the alert stores a pointer to that review — an
  alert cannot be closed by an unexplained click.
- **Tasks attached to an alert cannot be ticked off or cancelled.** They are
  discharged by reviewing the case. Otherwise a Red case would lose its
  obligation with no clinical record.
- **Auto-created tasks start unassigned.** The system does not know who is on
  shift, and a visible shared queue is better than a guessed owner.

Endpoints: `GET /api/alerts`, `POST /api/alerts/{id}/acknowledge`,
`GET /api/tasks`, `POST /api/tasks/{id}/claim`, `POST /api/tasks/{id}/assign`,
`POST /api/tasks/{id}/status`.

---

## Active Learning queue

When a clinician submits per-cell corrections, each becomes a
`feedback_labels` row carrying the model's prediction copied from the sealed
bundle and the bundle hash it was made against — so the correction keeps its
context even after a re-analysis changes the current result.

```text
Clinician correction        →  pending_validation
Senior specialist validates →  accepted | rejected
Export                      →  golden-dataset candidates
                            →  versioned dataset, independent test, controlled release
```

- **A reviewer cannot validate their own correction.** Second pair of eyes,
  enforced in the endpoint.
- **Export is not training.** The response carries an explicit warning, and
  `ml_engineer` can export but never validate.
- Nothing here retrains a model. That remains a separate, controlled release
  (`intended_use.md` §13).

Endpoints: `GET /api/feedback`, `POST /api/feedback/{id}/validate`,
`GET /api/feedback/export`.

---

## Audit trail

`GET /api/audit` filters by action, entity, actor and time range. Reading the
trail is itself an audited event: an investigator's access to a case history
is part of that history. There is no write, update or delete route — asserted
by test.

---

## Retention and deletion

```powershell
# report only — safe to schedule immediately
.\.venv-1\Scripts\python.exe scripts\apply_retention.py

# actually delete
.\.venv-1\Scripts\python.exe scripts\apply_retention.py --confirm
```

A purge removes the image, the crops and every bundle artifact. It **keeps**
the case row, its consensus colour, its integrity hashes and its audit trail:
the fact that a critical signal existed is itself a record a laboratory must
not lose. The bundle JSON is replaced by a tombstone that preserves the hash
chain, so the audit remains verifiable after the pixels are gone.

Rules:

- **Only closed cases are eligible.** A retention timer must never delete
  evidence a clinician has not yet seen.
- **No policy means no purge.** `retention_days` is null by default —
  a retention period is set by the laboratory's own policy and local law, not
  by this software.
- **Dry run is the default**, both in the CLI and at
  `POST /api/retention/purge`.

**This is deletion, not cryptographic shredding.** A backup taken before the
purge still contains the material. Backup retention must be at least as
strict as case retention, or the purge is cosmetic.

---

## Backups

```powershell
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --output-dir D:\hemoscan-backups
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --verify D:\hemoscan-backups\<stamp>
```

`--verify` restores the dump into a scratch database and prints table counts.
A backup of a medical system is only real once a restore has been rehearsed —
run it on a schedule, not once.

Requires the PostgreSQL client tools on PATH. Without them, dump from the
container instead:

```powershell
docker exec hemoscan-postgres pg_dump -U hemoscan hemoscan > dump.sql
```

---

## Encryption

| Layer | Status |
|---|---|
| Passwords | Argon2id, OWASP parameters |
| Recovery codes | Argon2id, single use |
| Objects at rest | SSE-S3 (`HEMOSCAN_S3_SERVER_SIDE_ENCRYPTION`) |
| Database at rest | **Host responsibility** — encrypted volume |
| In transit | **Deployment responsibility** — HTTPS terminator in front of uvicorn |
| Backups | **Operator responsibility** — encrypt the backup target |

The three marked items are deliberately outside the application: they are
deployment decisions, and claiming them in code would be misleading. They
belong on the pilot checklist in `intended_use.md` §14.3.

---

## Still open before a pilot

- HTTPS termination and certificate management.
- Database volume encryption on the host.
- SSE-KMS with a customer-managed key instead of SSE-S3.
- Lab Radar aggregation endpoints (`lab_radar:read` exists, no route yet).
- A written retention period agreed with the pilot laboratory.
- A rehearsed restore, performed by someone other than the person who wrote
  the backup script.

# HemoScan backend deployment kit

This directory is an isolated production deployment package. It does not
change the application, frontend, ML pipelines, or the existing local
development deployment.

## What it deploys

```text
Render frontend
      |
      | HTTPS
      v
Caddy reverse proxy (80/443, TLS, exact-origin CORS)
      |
      v
FastAPI API
      |---------------------|
      |          |          |             |
 PostgreSQL    Redis      MinIO       Ollama gateway
                 |                     |
                 v                     v
       CPU Twin Brain worker     MiniMax/Nemotron Cloud
       PyTorch + Keras, 14 models
```

The API and worker share upload/report volumes. Model weights are mounted
read-only from `models/`; they are not copied into a Docker image. Database,
queue, object storage, uploads, reports, and TLS certificates use persistent
Docker volumes.

## Recommended free MVP host

Use an Oracle Cloud Always Free ARM Ubuntu VM with:

- 2 OCPU;
- 12 GB RAM;
- at least 100 GB boot/block storage;
- inbound ports 22, 80, and 443 only.

This is CPU inference. It is suitable for an MVP demonstration, not for a
latency or clinical-performance claim. The first analysis is slower because
both ML frameworks must load. Do not send identifiable patient data until
security, legal, backup, monitoring, and clinical validation work is complete.

## 1. Install Docker on the server

Connect through SSH and install Docker Engine plus the Compose plugin using
Docker's official Ubuntu instructions. Then verify:

```bash
docker --version
docker compose version
```

Add your user to the Docker group if needed, log out, and log in again:

```bash
sudo usermod -aG docker "$USER"
```

## 2. Get the repository and model weights

```bash
git clone https://github.com/liberty74/hemoscan.git
cd hemoscan
```

The 14 model checkpoints must exist under the paths recorded in
`configs/model_registry.json`. If GitHub does not contain the weights, copy
the local `models` directory to the server from PowerShell:

```powershell
scp -r "C:\Users\admin\Desktop\HemoScan_AI\models" USER@SERVER_IP:~/hemoscan/
```

Do not rename checkpoint directories. `preflight.sh` verifies every model
against the registry SHA-256 before deployment.

## 3. Create production secrets

On the server:

```bash
cp deploy_backend/.env.production.example deploy_backend/.env.production
openssl rand -hex 48
openssl rand -base64 32
nano deploy_backend/.env.production
chmod 600 deploy_backend/.env.production
```

Replace every `CHANGE_ME`.

Generate URL-safe hexadecimal database and storage passwords, for example:

```bash
openssl rand -hex 32
openssl rand -hex 32
```

Avoid characters such as `@`, `:`, `$`, `#`, and spaces in these two
passwords because the database password is embedded in a connection URL and
Docker Compose also parses dollar signs.

Three more secrets keep the services apart (audit S05):

- `HEMOVAULT_ACCESS_KEY` / `HEMOVAULT_SECRET_KEY` — the account the API and
  the worker use for object storage. `minio-init` creates it with a policy
  limited to the HemoVault bucket (objects and their versions only); the MinIO
  root credentials are no longer given to the application containers.
- `REDIS_PASSWORD` — Redis now requires a password, also inside the Compose
  network. Use `openssl rand -hex 32`: it is placed in a `redis://` URL.

Images are pinned by digest in `docker-compose.prod.yml`. To update one, read
its changelog, replace the tag and digest together and run it on staging
first. `python deploy_backend/scripts/check_storage_policy.py` starts MinIO,
minio-init and Redis from this compose file with throwaway secrets and checks
that the application account can write (encrypted), version, read and delete
every version in HemoVault, cannot create or delete buckets or read another
bucket, and that Redis refuses a client without the password (passed on
10 October 2026). Run it again after changing the images or the policy.

For a domain, set:

```dotenv
HEMOSCAN_API_SITE_ADDRESS=api.your-domain.example
```

Create an `A` DNS record pointing that hostname to the VM public IP. Caddy
will request and renew HTTPS automatically.

For a temporary IP-only MVP, set:

```dotenv
HEMOSCAN_API_SITE_ADDRESS=http://YOUR_PUBLIC_IP
```

That option is unencrypted HTTP and must not be used for patient data.

Keep the frontend origin exact:

```dotenv
HEMOSCAN_FRONTEND_ORIGIN=https://hemoscan-labos.onrender.com
```

## 4. Validate and deploy

```bash
chmod +x deploy_backend/scripts/*.sh deploy_backend/api-entrypoint.sh
./deploy_backend/scripts/preflight.sh
./deploy_backend/scripts/deploy.sh
```

The first worker build downloads PyTorch and TensorFlow and can take a long
time. Watch it instead of repeatedly restarting:

```bash
docker compose \
  --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml \
  logs -f api worker
```

Check service state:

```bash
docker compose \
  --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml \
  ps
```

Check the public API:

```bash
curl http://YOUR_PUBLIC_IP/api/health
```

or, with a domain:

```bash
curl https://api.your-domain.example/api/health
```

Expected status is `ok` with database, Redis, and object storage all `true`.

## 5. Connect the Render frontend

In the Render static-site environment settings set:

```dotenv
VITE_USE_MOCKS=false
VITE_API_BASE_URL=https://api.your-domain.example
```

For IP-only testing use `http://YOUR_PUBLIC_IP`, but a browser may block that
as mixed content when the frontend itself uses HTTPS. In practice, use a
domain and HTTPS.

Trigger a new frontend deployment after changing Vite environment variables;
Vite embeds them at build time.

## 6. Activate the MiniMax/Nemotron council

The production configuration disables council calls by default, even if
provider credentials or an Ollama sign-in already exist. Before enabling it,
approve the processing destination and the permitted data use. The council
sends aggregate medical facts; removing direct patient identifiers does not
automatically make those facts unrestricted data.

For an approved research deployment, set
`HEMOSCAN_COUNCIL_PRODUCTION_ENABLED=true` in `.env.production`, then recreate
the API container to apply the setting. This flag also gates a fully local
council; an offline installation still needs a tested local model setup.

The Compose stack includes its own Ollama gateway because the Ollama process
on your Windows PC is not reachable from the cloud server. Sign in inside the
server container:

```bash
docker compose --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml \
  exec ollama ollama signin
```

Follow the displayed browser/device authorization instructions. Authentication
is stored in the persistent `ollama_data` volume. Then register the two cloud
models used by the existing council configuration:

```bash
docker compose --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml \
  exec ollama ollama pull nemotron-3-nano:30b-cloud

docker compose --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml \
  exec ollama ollama pull minimax-m3:cloud
```

These are cloud models: the Oracle VM only runs the gateway. Do not upload
identifiable medical data to an external LLM provider without an approved data
processing, privacy, and legal basis.

The core upload, Twin Brain inference, Case Bundle, reporting, workflow, and
Active Learning remain operational if Ollama Cloud is not authorized; only
the virtual council calls fail.

## Operations

Restart:

```bash
docker compose --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml restart
```

Update after a Git push:

```bash
git pull --ff-only
./deploy_backend/scripts/deploy.sh
```

Database backup:

```bash
./deploy_backend/scripts/backup.sh
```

Stop containers without deleting data:

```bash
docker compose --env-file deploy_backend/.env.production \
  -f deploy_backend/docker-compose.prod.yml down
```

Never add `-v` to that command unless you intentionally want to delete all
Docker volumes and their data.

## Security checklist before any pilot

- DNS and HTTPS are active; no IP-only HTTP.
- Only ports 22, 80, and 443 are public.
- SSH password login is disabled; use keys.
- `.env.production` is mode 600 and is not committed.
- MFA is enabled for required clinical roles.
- VM and database backups are tested with a restore.
- Model hashes pass `preflight.sh`.
- `/api/health` is monitored.
- CORS names only the real frontend origin.
- No MinIO, PostgreSQL, or Redis port is publicly exposed.
- Research-use-only and human-review boundaries remain visible.
- Do not claim clinical diagnosis or production medical-device readiness from
  an MVP deployment.

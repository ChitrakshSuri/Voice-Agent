# Deploying AUDÉ, end to end

## Which host?

The backend holds **long-lived WebSockets** (voice calls), needs **Postgres with pgvector**, and keeps its per-IP quota and spend
budget **in memory** (so exactly one app instance).

| Option | Verdict |
|---|---|
| **Vercel** | Not for the backend: serverless functions cannot hold a call's WebSocket. Could host only the static `client/`, which gains nothing here. |
| **Render** | Works (Docker web service + WebSockets). Needs a paid instance (free tier sleeps and drops calls) and a pgvector-capable Postgres (Render Postgres supports `CREATE EXTENSION vector`). |
| **Railway** | Works (Docker + WebSockets, pgvector template). Usage-billed; fine for one small instance. |
| **A single VPS** (Hetzner / DigitalOcean, about $5–7/month) | **Recommended.** Your existing `docker-compose.prod.yml` runs as is, one instance, one bill, full control. Caddy adds automatic HTTPS. |

If you want zero server upkeep, pick Railway (or Render) and use the "Managed platform" notes at the end.

## Path A: single VPS (recommended)

1. **Server**: Ubuntu 24.04, 2 GB RAM. Install Docker (`curl -fsSL https://get.docker.com | sh`). Firewall: allow 22, 80, 443 only.
2. **DNS**: add an `A` record `ai.chitrakshsuri.in` → the server IP.
3. **Code and secrets**:
   ```bash
   git clone git@github.com:ChitrakshSuri/Voice-Agent.git && cd Voice-Agent
   cp .env.example .env && nano .env
   ```
   Set the provider keys (`ANTHROPIC_API_KEY`, `DEEPGRAM_API_KEY`, `SMALLEST_API_KEY`, Cloudflare embedding vars with
   `EMBEDDING_PROVIDER=cloudflare`), a long random `POSTGRES_PASSWORD`, `ALLOWED_ORIGINS=https://www.chitrakshsuri.in,https://ai.chitrakshsuri.in`,
   `VISITOR_MAX_SESSION_S=180`, and optionally `KNOWLEDGE_ADMIN_TOKEN`. Keep the same values for any variable your local run depends on
   (for example `VISITOR_REQUIRE_VERIFIED`, `AGENT_*`).
4. **Start the stack**:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
   ```
5. **Move your data (do not re-ingest).** Your knowledge base lives in the local database and is newer than the seed files.
   On your laptop:
   ```bash
   docker compose exec -T db pg_dump -U voice -d voice --no-owner -Fc > aude.dump
   scp aude.dump you@SERVER:~/Voice-Agent/
   ```
   On the server (the app creates its schema on first start; restore over it):
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.prod.yml exec -T db pg_restore -U voice -d voice --clean --if-exists --no-owner < aude.dump
   docker compose -f docker-compose.yml -f docker-compose.prod.yml exec db psql -U voice -d voice -c "select count(*) from public.knowledge_chunks"
   ```
   Expect 413 (or your current count). Adjust the user and database names if your `.env` differs.
6. **HTTPS with Caddy** (on the host, proxying to the stack on port 8080):
   ```
   # /etc/caddy/Caddyfile
   ai.chitrakshsuri.in {
       reverse_proxy 127.0.0.1:8080
   }
   ```
   `sudo apt install caddy`, then `sudo systemctl reload caddy`. WebSockets pass through automatically.
   Important: nginx now sits behind Caddy. In `frontend/nginx.prod.conf` add `set_real_ip_from <Docker gateway or host IP>;`
   and `real_ip_header X-Forwarded-For;`, then rebuild. Without it every visitor shares one IP and one quota. Check the
   app logs after a test visit to confirm it sees your real IP.
7. **Smoke test**:
   - `curl https://ai.chitrakshsuri.in/health`
   - open `/chat`, ask "Which AI projects has Chitraksh built?" and confirm a grounded, cited answer;
   - open `/voice` once and talk (this spends one of the daily calls);
   - `curl -i https://ai.chitrakshsuri.in/metrics` and `/api/knowledge/ingest` must be refused.
8. **Add to the portfolio**:
   `<script src="https://ai.chitrakshsuri.in/widget.js" defer></script>`.
   Only `https://www.chitrakshsuri.in` and `https://chitrakshsuri.in` can frame `/embed`.

## Before you announce it

- Set **spend limits** at Anthropic, Deepgram, Smallest AI and Cloudflare. The app's own daily budget resets on restart.
- Keep **one** app instance. Do not scale horizontally until the quota and budget move to a shared store.
- Back up: a nightly `pg_dump` to somewhere off the server (cron plus `rclone`, or the provider's snapshots).
- Rollback: `git checkout <previous-sha> && docker compose ... up -d --build`. The database is untouched by code rollbacks.
- Updates: `git pull && docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build`.

## Managed platform notes (Render / Railway)

- Create a **Postgres with pgvector** and run `CREATE EXTENSION vector;` once, then restore `aude.dump` into it with `pg_restore` using its external connection string.
- Deploy the **root `Dockerfile`** as the backend with the same env vars; set `DATABASE_URL` to the managed database, `TRUST_PROXY_HEADERS=true`,
  `METRICS_ENABLED=false`, `DEBUG_ENDPOINTS_ENABLED=false`, and exactly one instance.
- Serve the frontend from a second service built from `frontend/Dockerfile.prod`, or from the same domain so `/ws` and `/api` are same-origin. Keep its
  nginx upstream pointing at the backend's private hostname. Add a custom domain `ai.chitrakshsuri.in` and use the platform's TLS.
- Make sure the proxy chain forwards the visitor IP (`X-Forwarded-For`), or the per-IP quota will treat everyone as one visitor.
- Use a paid always-on instance; sleeping instances drop calls.

## What the public edge exposes

Pages, `/ws`, `/health`, and the read/ask endpoints under `/api/knowledge/`. Not reachable: `/metrics`, `/api/debug*`,
`/api/knowledge/ingest`; the `Authorization` header is stripped, so the admin token cannot be used from outside.

> Status: this stack has been tested locally, but the production compose and nginx config have not yet been run on a real server. Expect to adjust step 6 once.

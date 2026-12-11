# Deploying the assistant (host not chosen yet)

One codebase, two experiences: the full assistant page (`/assistant.html`, e.g. `ai.chitrakshsuri.in`) and the compact `/embed` page that the
portfolio loads in an iframe through `widget.js`.

## Run the production stack
1. In `.env` (never committed): the provider keys, a real `POSTGRES_PASSWORD`, `ALLOWED_ORIGINS=https://www.chitrakshsuri.in`,
   `VISITOR_MAX_SESSION_S=180`, and optionally `KNOWLEDGE_ADMIN_TOKEN` (used only through a private path, never the public edge).
2. `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build` (serves HTTP on `WEB_PORT`, default 8080).
3. Put TLS in front (load balancer, Caddy, Cloudflare). Calls need https/wss. Behind another proxy, add
   `set_real_ip_from <proxy>; real_ip_header X-Forwarded-For;` to `frontend/nginx.prod.conf` so per-IP limits see the visitor.
4. Set a spend limit at the model/voice providers too: the app's own daily budget lives in memory and resets on restart.

## Add it to the portfolio
`<script src="https://ai.chitrakshsuri.in/widget.js" defer></script>`
Only `https://www.chitrakshsuri.in` and `https://chitrakshsuri.in` may frame `/embed` (CSP `frame-ancestors`).

## What the public edge exposes
Pages, `/ws`, `/health`, and the read/ask endpoints under `/api/knowledge/`. Not reachable: `/metrics`, `/api/debug*`,
`/api/knowledge/ingest`, and the `Authorization` header is stripped, so the admin token cannot be used from outside.

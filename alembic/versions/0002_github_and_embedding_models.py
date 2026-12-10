"""GitHub repositories + embedding model tracking.

* knowledge_chunks.embedding_model: which model produced each vector. Search only compares vectors of the CURRENT model,
  so changing provider can never mix incompatible vectors; `cli reembed` rewrites them in place (chunk ids and
  document metadata are preserved).
* profile.contact / contact_public: phone and email live here and are only ever returned when contact_public is true
  (default false), whatever the profile's own visibility is.
* github_repos: one row per public repository found by `cli github-sync` (metadata, sync state, review state).
  Repositories are PRIVATE and UNVERIFIED until you approve them.

Revision ID: 0002
Revises: 0001
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

STATEMENTS = [
    "ALTER TABLE profile ADD COLUMN IF NOT EXISTS contact jsonb NOT NULL DEFAULT '{}'",
    "ALTER TABLE profile ADD COLUMN IF NOT EXISTS contact_public boolean NOT NULL DEFAULT false",
    "ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_model text",
    "UPDATE knowledge_chunks SET embedding_model = 'hash-v1-384' WHERE embedding IS NOT NULL AND embedding_model IS NULL",
    "CREATE INDEX IF NOT EXISTS knowledge_chunks_model_idx ON knowledge_chunks (embedding_model)",
    """
CREATE TABLE IF NOT EXISTS github_repos (
    id              serial PRIMARY KEY,
    full_name       text NOT NULL UNIQUE,              -- owner/name
    name            text NOT NULL,
    description     text,
    url             text NOT NULL,
    homepage        text,
    language        text,
    topics          text[] NOT NULL DEFAULT '{}',
    stars           int NOT NULL DEFAULT 0,
    forks           int NOT NULL DEFAULT 0,
    is_fork         boolean NOT NULL DEFAULT false,
    archived        boolean NOT NULL DEFAULT false,
    default_branch  text,
    created_at_gh   timestamptz,
    pushed_at       timestamptz,
    updated_at_gh   timestamptz,
    head_sha        text,                              -- latest commit on the default branch at the last sync
    project_slug    text,                              -- linked structured project, if one matches
    excluded        boolean NOT NULL DEFAULT false,    -- never synced, no documents kept
    sync_status     text NOT NULL DEFAULT 'pending' CHECK (sync_status IN ('pending','synced','unavailable','error','excluded')),
    sync_error      text,
    last_synced_at  timestamptz,
    source          text,
    visibility      text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
)
    """,
    "CREATE INDEX IF NOT EXISTS github_repos_project_idx ON github_repos (project_slug)",
]


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("ALTER TABLE profile DROP COLUMN IF EXISTS contact_public")
    op.execute("ALTER TABLE profile DROP COLUMN IF EXISTS contact")
    op.execute("DROP TABLE IF EXISTS github_repos CASCADE")
    op.execute("DROP INDEX IF EXISTS knowledge_chunks_model_idx")
    op.execute("ALTER TABLE knowledge_chunks DROP COLUMN IF EXISTS embedding_model")

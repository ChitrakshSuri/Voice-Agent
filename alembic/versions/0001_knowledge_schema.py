"""Personal Knowledge Engine schema.

Every table carries the same provenance columns:
  source               where the fact came from ("resume", "github:owner/repo", "manual")
  visibility           'public' = anonymous visitors may see it; 'private' = never exposed (the DEFAULT)
  verification_status  'verified' (owner confirmed) | 'unverified' (ingested, not yet confirmed) | 'outdated' (never shown)

Revision ID: 0001
Revises:
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

STATEMENTS = [
    """
CREATE EXTENSION IF NOT EXISTS vector
    """,
    """
CREATE TABLE IF NOT EXISTS profile (
    id          serial PRIMARY KEY,
    slug        text NOT NULL UNIQUE DEFAULT 'main',
    full_name   text NOT NULL,
    headline    text,
    summary     text,
    location    text,
    links       jsonb NOT NULL DEFAULT '{}',
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
)
    """,
    """
CREATE TABLE IF NOT EXISTS experience (
    id              serial PRIMARY KEY,
    company         text NOT NULL,
    title           text NOT NULL,
    employment_type text NOT NULL DEFAULT 'full_time',   
    location        text,
    start_date      date NOT NULL,
    end_date        date,                                
    description     text,
    technologies    text[] NOT NULL DEFAULT '{}',
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (company, title, start_date)
)
    """,
    """
CREATE TABLE IF NOT EXISTS projects (
    id           serial PRIMARY KEY,
    slug         text NOT NULL UNIQUE,
    name         text NOT NULL,
    summary      text,
    description  text,
    repo_url     text,
    demo_url     text,
    status       text,                                   
    started_on   date,
    technologies text[] NOT NULL DEFAULT '{}',
    tags         text[] NOT NULL DEFAULT '{}',
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
)
    """,
    """
CREATE TABLE IF NOT EXISTS skills (
    id          serial PRIMARY KEY,
    name        text NOT NULL,
    category    text,                                    
    proficiency text,
    years       numeric(4,1),
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
)
    """,
    """
CREATE UNIQUE INDEX IF NOT EXISTS skills_name_uq ON skills (lower(name))
    """,
    """
CREATE TABLE IF NOT EXISTS education (
    id          serial PRIMARY KEY,
    institution text NOT NULL,
    degree      text,
    field       text,
    start_year  int,
    end_year    int,
    description text,
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (institution, degree, start_year)
)
    """,
    """
CREATE TABLE IF NOT EXISTS certifications (
    id             serial PRIMARY KEY,
    name           text NOT NULL,
    issuer         text,
    issued_on      date,
    credential_url text,
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (name, issuer)
)
    """,
    """
CREATE TABLE IF NOT EXISTS knowledge_documents (
    id           serial PRIMARY KEY,
    title        text NOT NULL,
    kind         text NOT NULL DEFAULT 'document',       
    source_uri   text NOT NULL UNIQUE,                   
    project_slug text,
    content_hash text NOT NULL,                          
    metadata     jsonb NOT NULL DEFAULT '{}',
    source      text, visibility text NOT NULL DEFAULT 'private' CHECK (visibility IN ('public','private')),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status IN ('verified','unverified','outdated')),
    created_at  timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now()
)
    """,
    """
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id          serial PRIMARY KEY,
    document_id int NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
    ordinal     int NOT NULL,
    heading     text,
    content     text NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(heading,'') || ' ' || content)) STORED,
    embedding   vector(384),                              
    UNIQUE (document_id, ordinal)
)
    """,
    """
CREATE INDEX IF NOT EXISTS knowledge_chunks_tsv_idx ON knowledge_chunks USING gin (tsv)
    """,
    """
CREATE INDEX IF NOT EXISTS knowledge_chunks_emb_idx ON knowledge_chunks USING hnsw (embedding vector_cosine_ops)
    """,
    """
CREATE INDEX IF NOT EXISTS knowledge_documents_project_idx ON knowledge_documents (project_slug)
    """,
    """
CREATE INDEX IF NOT EXISTS projects_tech_idx ON projects USING gin (technologies)
    """,
    """
CREATE INDEX IF NOT EXISTS projects_tags_idx ON projects USING gin (tags)
    """,
]

TABLES = ["knowledge_chunks", "knowledge_documents", "certifications", "education", "skills", "projects", "experience", "profile"]


def upgrade() -> None:
    for statement in STATEMENTS:  # one statement at a time: asyncpg cannot run several in one call
        op.execute(statement)


def downgrade() -> None:
    for table in TABLES:
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")

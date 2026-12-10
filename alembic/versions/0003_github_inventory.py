"""GitHub inventory: how each repository was classified and what its source tree looks like.

* category / category_source / category_reason: deterministic, evidence-based classification (see app/knowledge/inventory.py).
  category_source is 'auto' until the owner overrides it with `cli github-classify` ('manual'); a manual choice is never
  overwritten by a later sync.
* structure: compact summary of the repository tree (top-level entries, manifests, file counts by extension). Not file contents.
* readme_chars / doc_count: how much documentation the repository actually has (used by the completeness audit).

Revision ID: 0003
Revises: 0002
"""
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

COLUMNS = [
    "category text",
    "category_source text NOT NULL DEFAULT 'auto'",
    "category_reason text",
    "structure jsonb",
    "readme_chars int",
    "doc_count int",
]


def upgrade() -> None:
    for c in COLUMNS:
        op.execute(f"ALTER TABLE github_repos ADD COLUMN IF NOT EXISTS {c}")


def downgrade() -> None:
    for c in COLUMNS:
        op.execute(f"ALTER TABLE github_repos DROP COLUMN IF EXISTS {c.split()[0]}")

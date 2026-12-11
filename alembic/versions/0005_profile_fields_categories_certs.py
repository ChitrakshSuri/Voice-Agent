"""Fields the public assistant and portfolio need: profile photo/availability/roles/interests/resume link, project category and origin,
certification details (credential id, kind: certificate or job simulation, extra details). Additive only: nothing is dropped or rewritten.

Revision ID: 0005
Revises: 0004
"""
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE profile ADD COLUMN IF NOT EXISTS photo_url text")
    op.execute("ALTER TABLE profile ADD COLUMN IF NOT EXISTS availability text")
    op.execute("ALTER TABLE profile ADD COLUMN IF NOT EXISTS roles_sought text[] NOT NULL DEFAULT '{}'")
    op.execute("ALTER TABLE profile ADD COLUMN IF NOT EXISTS interests jsonb NOT NULL DEFAULT '[]'::jsonb")  # [{name, kind: professional|personal}]
    op.execute("ALTER TABLE profile ADD COLUMN IF NOT EXISTS resume_url text")
    op.execute("ALTER TABLE projects ADD COLUMN IF NOT EXISTS category text NOT NULL DEFAULT 'other'")
    op.execute("ALTER TABLE projects ADD COLUMN IF NOT EXISTS origin text NOT NULL DEFAULT 'personal'")
    op.execute("ALTER TABLE projects DROP CONSTRAINT IF EXISTS projects_category_check")
    op.execute("ALTER TABLE projects ADD CONSTRAINT projects_category_check CHECK (category IN ('featured','other','archive'))")
    op.execute("ALTER TABLE projects DROP CONSTRAINT IF EXISTS projects_origin_check")
    op.execute("ALTER TABLE projects ADD CONSTRAINT projects_origin_check CHECK (origin IN ('personal','employer','academic'))")
    op.execute("ALTER TABLE certifications ADD COLUMN IF NOT EXISTS credential_id text")
    op.execute("ALTER TABLE certifications ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'certificate'")
    op.execute("ALTER TABLE certifications ADD COLUMN IF NOT EXISTS details jsonb NOT NULL DEFAULT '{}'::jsonb")
    op.execute("ALTER TABLE certifications DROP CONSTRAINT IF EXISTS certifications_kind_check")
    op.execute("ALTER TABLE certifications ADD CONSTRAINT certifications_kind_check CHECK (kind IN ('certificate','job_simulation'))")


def downgrade() -> None:
    for t, cols in (("certifications", ("details", "kind", "credential_id")), ("projects", ("origin", "category")),
                    ("profile", ("resume_url", "interests", "roles_sought", "availability", "photo_url"))):
        for c in cols:
            op.execute(f"ALTER TABLE {t} DROP COLUMN IF EXISTS {c}")

"""A second, 1024-dimensional embedding column for hosted BAAI/bge-m3, next to the original 384-dimensional one.

Why a new column instead of reshaping `embedding`: the old vectors (bge-small, 384) stay untouched until the new index has been
validated, so search never has a gap and rollback is just switching EMBEDDING_PROVIDER back. Each column has its own
`*_model` column, so vectors of different models are never compared; chunk ids, text and metadata are shared (no duplicate chunks).
`cli embedding-drop-old` removes the old column's vectors later, only when you ask.

Revision ID: 0004
Revises: 0003
"""
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_1024 vector(1024)")
    op.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_model_1024 text")
    op.execute("CREATE INDEX IF NOT EXISTS knowledge_chunks_emb1024_idx ON knowledge_chunks USING hnsw (embedding_1024 vector_cosine_ops)")
    op.execute("CREATE INDEX IF NOT EXISTS knowledge_chunks_model1024_idx ON knowledge_chunks (embedding_model_1024)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS knowledge_chunks_model1024_idx")
    op.execute("DROP INDEX IF EXISTS knowledge_chunks_emb1024_idx")
    op.execute("ALTER TABLE knowledge_chunks DROP COLUMN IF EXISTS embedding_model_1024")
    op.execute("ALTER TABLE knowledge_chunks DROP COLUMN IF EXISTS embedding_1024")

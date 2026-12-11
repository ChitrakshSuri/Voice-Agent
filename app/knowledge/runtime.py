from app.config import Settings
from app.knowledge.db import Database
from app.knowledge.embeddings import EmbeddingConfigError, UnavailableEmbedder, make_embedder
from app.utils.logging import get_logger

log = get_logger("knowledge")
from app.knowledge.repository import Repository, set_visitor_policy
from app.knowledge.safety import set_canonical_linkedin
from app.knowledge.service import KnowledgeService


def build_knowledge(settings: Settings) -> tuple[KnowledgeService, Database] | None:
    """None when the feature is off or no DATABASE_URL is set: the voice agent then runs exactly as before."""
    if not (settings.knowledge_enabled and settings.database_url):
        return None
    set_visitor_policy(settings.visitor_require_verified)
    set_canonical_linkedin(settings.owner_linkedin_url)
    db = Database(settings.database_url, schema=settings.knowledge_db_schema or None)
    try:
        embedder = make_embedder(settings)
    except EmbeddingConfigError as e:  # keep the assistant up with full-text search; vector search stays off until this is fixed (never a silent local fallback)
        log.error("embedding_provider_not_configured", extra={"reason": str(e)})
        embedder = UnavailableEmbedder(settings.embedding_dim, str(e))
    service = KnowledgeService(Repository(db), embedder, top_k=settings.knowledge_top_k)
    return service, db

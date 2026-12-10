from app.config import Settings
from app.knowledge.db import Database
from app.knowledge.embeddings import make_embedder
from app.knowledge.repository import Repository
from app.knowledge.service import KnowledgeService


def build_knowledge(settings: Settings) -> tuple[KnowledgeService, Database] | None:
    """None when the feature is off or no DATABASE_URL is set: the voice agent then runs exactly as before."""
    if not (settings.knowledge_enabled and settings.database_url):
        return None
    db = Database(settings.database_url, schema=settings.knowledge_db_schema or None)
    service = KnowledgeService(Repository(db), make_embedder(settings), top_k=settings.knowledge_top_k)
    return service, db

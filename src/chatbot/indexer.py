from chatbot.chunker import split_and_enrich
from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_collection_documents, get_vector_store, lock_collection_update


logger = get_logger(__name__)


def index_policy_document(
    file_path: str,
    doc_id: str,
    department: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> dict:
    """변경된 청크를 적재한 뒤 교체되거나 없어진 청크를 정리한다."""
    collection = settings.CHATBOT_COLLECTION
    chunks = split_and_enrich(file_path, doc_id, department, chunk_size, chunk_overlap)
    current = {}
    for chunk in chunks:
        index = chunk.metadata["chunk_index"]
        content_hash = chunk.metadata["content_hash"]
        current[f"{doc_id}_{index}_{content_hash[:8]}"] = chunk

    with lock_collection_update(collection, doc_id):
        existing = {
            document.id: document.metadata
            for document in get_collection_documents(collection, {"doc_id": {"$eq": doc_id}}, include_text=False)
        }
        changed = {id_: document for id_, document in current.items() if existing.get(id_) != document.metadata}
        stale_ids = sorted(existing.keys() - current.keys())
        store = get_vector_store(collection)
        if changed:
            store.add_documents(list(changed.values()), ids=list(changed))
        if stale_ids:
            store.delete(ids=stale_ids, collection_only=True)

    skipped = len(current) - len(changed)
    logger.info("[%s] 청크 적재 %d건, 스킵 %d건, 기존 청크 제거 %d건", doc_id, len(changed), skipped, len(stale_ids))
    return {
        "doc_id": doc_id,
        "department": department,
        "total_chunks": len(current),
        "inserted_chunks": len(changed),
        "skipped_chunks": skipped,
        "removed_chunks": len(stale_ids),
    }

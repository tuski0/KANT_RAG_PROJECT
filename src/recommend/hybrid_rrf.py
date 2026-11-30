from langchain_core.documents import Document

from recommend.bm25_retriever import catalog_filters, full_model_codes, search_bm25_catalog
from shared.core.config import settings
from shared.core.vector_store import get_vector_store


def search_vector_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    """카테고리와 가격으로 후보를 제한한 뒤 코사인 유사도로 검색한다."""
    filters = catalog_filters(category, max_budget)
    store = get_vector_store(settings.RECOMMEND_COLLECTION)
    return store.similarity_search_with_relevance_scores(query, k=top_k, filter=filters or None)


def hybrid_rrf_search(
    keyword_query: str,
    semantic_query: str,
    bm25_weight: float = 0.6,
    vector_weight: float = 0.4,
    rrf_k: int = 60,
    top_k: int = 5,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[dict]:
    """상품 ID로 RRF를 합산하고, 완전 일치 모델군을 RRF 순서로 먼저 보여준다."""
    filters = {"top_k": top_k * 3, "category": category, "max_budget": max_budget}
    exact_codes = full_model_codes(keyword_query) if bm25_weight else set()
    ranked_lists = (
        ("bm25_rank", bm25_weight, search_bm25_catalog(keyword_query, **filters) if bm25_weight else []),
        ("vector_rank", vector_weight, search_vector_catalog(semantic_query, **filters) if vector_weight else []),
    )
    by_product = {}
    for rank_field, weight, hits in ranked_lists:
        for rank, (document, _) in enumerate(hits, start=1):
            item = by_product.setdefault(
                document.metadata["product_id"],
                {
                    "document": document,
                    "bm25_rank": None,
                    "vector_rank": None,
                    "exact_model_match": document.metadata["model_code"].lower() in exact_codes,
                    "rrf_score": 0.0,
                },
            )
            item[rank_field] = rank
            item["rrf_score"] += weight / (rrf_k + rank)

    results = sorted(
        by_product.values(), key=lambda item: (item["exact_model_match"], item["rrf_score"]), reverse=True,
    )[:top_k]
    for item in results:
        item["rrf_score"] = round(item["rrf_score"], 6)
    return results

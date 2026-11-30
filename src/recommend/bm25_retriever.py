import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.config import settings
from shared.core.vector_store import MetadataFilters, get_collection_documents


CATALOG_TOKEN = re.compile(r"[\w\-/]+")
CATALOG_MODEL_CODE = re.compile(r"(?P<base>.+)-kr\d+")
HYPHENS = str.maketrans("‐‑‒–−", "-----")


def full_model_codes(text: str) -> set[str]:
    tokens = CATALOG_TOKEN.findall(text.lower().translate(HYPHENS))
    return {token for token in tokens if CATALOG_MODEL_CODE.fullmatch(token)}


def tokenize_korean_catalog(text: str) -> list[str]:
    """복합 코드 전체, 접미사를 뗀 모델명, 개별 하이픈 구간을 보존한다."""
    tokens: list[str] = []
    for raw in CATALOG_TOKEN.findall(text.lower().translate(HYPHENS)):
        if len(raw) < 2:
            continue
        parts = [raw, *(part for part in raw.split("-") if len(part) > 1)]
        code = CATALOG_MODEL_CODE.fullmatch(raw)
        if code:
            parts.append(code["base"])
        tokens.extend(dict.fromkeys(parts))
    return tokens


def catalog_filters(category: str | None, max_budget: int | None) -> MetadataFilters:
    filters: MetadataFilters = {}
    if category:
        filters["category"] = {"$eq": category}
    if max_budget is not None:
        filters["price"] = {"$lte": max_budget}
    return filters


def fetch_filtered_catalog_docs(category: str | None = None, max_budget: int | None = None) -> list[Document]:
    return get_collection_documents(settings.RECOMMEND_COLLECTION, catalog_filters(category, max_budget))


def search_bm25_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    docs = fetch_filtered_catalog_docs(category, max_budget)
    query_tokens = tokenize_korean_catalog(query)
    if not docs or not query_tokens:
        return []

    corpus = [tokenize_korean_catalog(doc.page_content) for doc in docs]
    bm25 = BM25Okapi(corpus)
    terms = set(query_tokens)
    scores = bm25.get_scores(query_tokens)
    exact_codes = full_model_codes(query)
    matches = [
        (doc, float(score))
        for doc, score, frequencies in zip(docs, scores, bm25.doc_freqs, strict=True)
        if terms.intersection(frequencies)
    ]
    matches.sort(key=lambda hit: (hit[0].metadata["model_code"].lower() in exact_codes, hit[1]), reverse=True)
    return matches[:top_k]

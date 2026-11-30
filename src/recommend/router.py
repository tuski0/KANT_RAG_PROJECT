from fastapi import APIRouter

from recommend.catalog_loader import sync_korean_products
from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import CatalogSyncRequest, HybridSearchRequest, PersonalizedRecommendRequest
from shared.core.schemas import APIResponse


router = APIRouter(prefix="/v1/recommend", tags=["[실습 2] 하이브리드 상품 추천"])


@router.post("/catalog/sync", response_model=APIResponse[dict])
def sync_catalog_endpoint(req: CatalogSyncRequest):
    data = sync_korean_products(file_path=req.file_path, batch_size=req.batch_size)
    return APIResponse.ok(data=data, message="상품 카탈로그 동기화가 완료되었습니다.")


@router.post("/search/hybrid", response_model=APIResponse[dict])
def hybrid_search_endpoint(req: HybridSearchRequest):
    hits = hybrid_rrf_search(
        keyword_query=req.query,
        semantic_query=req.query,
        bm25_weight=req.bm25_weight,
        vector_weight=req.vector_weight,
        rrf_k=req.rrf_k,
        top_k=req.top_k,
        category=req.category,
        max_budget=req.max_budget,
    )
    results = [
        {
            **hit["document"].metadata,
            "bm25_rank": hit["bm25_rank"],
            "vector_rank": hit["vector_rank"],
            "exact_model_match": hit["exact_model_match"],
            "rrf_score": hit["rrf_score"],
        }
        for hit in hits
    ]
    return APIResponse.ok(data={"query": req.query, "results": results})


@router.post("/personalized", response_model=APIResponse[dict])
def personalized_recommend_endpoint(req: PersonalizedRecommendRequest):
    activity = req.activity_log
    rewritten = rewrite_query_from_activity(req.user_request, activity)
    candidates = hybrid_rrf_search(
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        top_k=req.top_k * 2,
        category=activity.preferred_category,
        max_budget=activity.max_budget,
    )
    recommendations = rerank_and_compress_candidates(
        req.user_request, rewritten.intent_summary, candidates, req.top_k, activity,
    )
    return APIResponse.ok(data={
        "rewritten_queries": rewritten.model_dump(),
        "recommendations": recommendations,
    })

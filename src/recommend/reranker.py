from langchain_core.prompts import ChatPromptTemplate

from recommend.schemas import RerankOutput, UserActivityLog
from shared.core.vector_store import get_llm


RERANK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "후보 상품을 요청과 활동 이력에 맞는 순서로 재정렬하세요. "
        "요청에 정확한 모델코드가 있으면 해당 모델을 우선하세요. "
        "최근 검색이나 클릭의 모델코드는 현재 요청의 조건을 충족할 때만 우선하세요. "
        "같은 제품군의 파생 모델은 무게, GPU, RAM, 가격 등 요구한 조건을 대조해 구분하세요. "
        "각 후보 번호는 한 번만 선택하고 최대 {top_k}개를 반환하세요. "
        "스펙은 상세스펙 필드를 우선해 한 줄로 요약하고, 확인할 수 없는 사양은 쓰지 마세요. "
        "추천 사유는 해당 상품의 실제 스펙이나 리뷰와 고객의 검색·클릭 이력을 연결해 작성하세요.",
    ),
    (
        "human",
        "고객 요청: {request}\n구매 의도: {intent}\n최근 검색어: {searches}\n"
        "최근 클릭: {clicks}\n\n후보 상품 목록\n{candidates}",
    ),
])


def rerank_and_compress_candidates(
    user_request: str,
    intent_summary: str,
    hybrid_candidates: list[dict],
    top_k: int = 3,
    activity_log: UserActivityLog | None = None,
) -> list[dict]:
    if not hybrid_candidates:
        return []

    chain = RERANK_PROMPT | get_llm().with_structured_output(RerankOutput)
    output: RerankOutput = chain.invoke({
        "request": user_request,
        "intent": intent_summary,
        "searches": ", ".join(activity_log.recent_searches) if activity_log else "",
        "clicks": ", ".join(activity_log.clicked_products) if activity_log else "",
        "top_k": top_k,
        "candidates": "\n\n".join(
            f"[{index}] {item['document'].page_content}"
            for index, item in enumerate(hybrid_candidates, start=1)
        ),
    })

    recommendations = []
    seen = set()
    for selected in output.selected_items:
        index = selected.doc_index - 1
        if index in seen or not 0 <= index < len(hybrid_candidates):
            continue
        seen.add(index)
        item = hybrid_candidates[index]
        recommendations.append({
            **item["document"].metadata,
            "relevance_score": selected.relevance_score,
            "rrf_score": item["rrf_score"],
            "compressed_spec": " ".join(selected.compressed_spec.split()),
            "recommend_reason": selected.recommend_reason,
        })
        if len(recommendations) == top_k:
            break
    return recommendations

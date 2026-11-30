from langchain_core.prompts import ChatPromptTemplate

from recommend.bm25_retriever import full_model_codes
from recommend.schemas import RewrittenQueryOutput, UserActivityLog
from shared.core.vector_store import get_llm


REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "고객의 현재 요청과 최근 쇼핑 활동에서 두 가지 검색 질의를 작성하세요. "
        "keyword_query는 모델코드, 브랜드, 하드웨어 스펙을 공백으로 구분해 작성합니다. "
        "정확한 모델코드가 주어지면 하이픈과 접미사를 포함한 전체 코드를 유지하세요. "
        "semantic_query는 사용 시나리오와 필요한 기능을 문장으로 표현합니다. "
        "intent_summary에는 요청과 활동에서 확인한 구매 의도를 한 줄로 적습니다.",
    ),
    (
        "human",
        "현재 요청: {request}\n최근 검색어: {searches}\n최근 클릭: {clicks}\n"
        "관심 카테고리: {category}\n최대 예산: {budget}",
    ),
])


def rewrite_query_from_activity(user_request: str, activity_log: UserActivityLog) -> RewrittenQueryOutput:
    chain = REWRITE_PROMPT | get_llm().with_structured_output(RewrittenQueryOutput)
    rewritten: RewrittenQueryOutput = chain.invoke({
        "request": user_request,
        "searches": ", ".join(activity_log.recent_searches) or "없음",
        "clicks": ", ".join(activity_log.clicked_products) or "없음",
        "category": activity_log.preferred_category or "전체",
        "budget": f"{activity_log.max_budget:,}원" if activity_log.max_budget is not None else "제한 없음",
    })
    explicit_codes = full_model_codes(user_request)
    if not explicit_codes:
        explicit_codes = full_model_codes(" ".join(activity_log.recent_searches + activity_log.clicked_products))
    missing_codes = explicit_codes - full_model_codes(rewritten.keyword_query)
    if missing_codes:
        rewritten.keyword_query = " ".join([rewritten.keyword_query, *sorted(missing_codes)])
    return rewritten

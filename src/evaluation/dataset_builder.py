from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import TypeAdapter

from evaluation.schemas import EvalQAItem, PipelineMode
from recommend.hybrid_rrf import hybrid_rrf_search, search_vector_catalog
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import UserActivityLog
from shared.core.vector_store import get_llm


GOLDEN_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_golden_dataset.json"
GOLDEN_DATASET = TypeAdapter(list[EvalQAItem])
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "제공된 상품 문맥만 근거로 질문에 직접 답하세요. "
        "같은 제품군에서도 모델코드가 다르면 스펙과 가격을 섞지 마세요. "
        "모든 요구 조건에 맞는 모델이 있으면 해당 상품의 모델코드, 가격, 질문한 사양만 간결하게 답하세요. "
        "상세스펙을 우선하고, 질문에 맞는 상품이나 사양을 확인할 수 없다면 그 사실을 답하세요.",
    ),
    ("human", "상품 문맥\n{context}\n\n질문\n{question}"),
])


def load_golden_dataset() -> list[EvalQAItem]:
    return GOLDEN_DATASET.validate_json(GOLDEN_DATASET_PATH.read_bytes())


def collect_pipeline_outputs(
    pipeline_mode: PipelineMode, qa_items: list[EvalQAItem], top_k: int = 3,
) -> list[dict]:
    """두 검색 방식에 동일한 답변 체인을 사용해 문맥과 답변을 수집한다."""
    answer_chain = ANSWER_PROMPT | get_llm() | StrOutputParser()
    samples = []

    for item in qa_items:
        if pipeline_mode == "vector_only":
            contexts = [doc.page_content for doc, _ in search_vector_catalog(item.question, top_k=top_k)]
        else:
            activity = UserActivityLog(
                recent_searches=item.activity_keywords,
                clicked_products=[],
                preferred_category=item.category,
                max_budget=item.max_budget,
            )
            rewritten = rewrite_query_from_activity(item.question, activity)
            candidates = hybrid_rrf_search(
                keyword_query=rewritten.keyword_query,
                semantic_query=rewritten.semantic_query,
                top_k=top_k * 2,
                category=item.category,
                max_budget=item.max_budget,
            )
            reranked = rerank_and_compress_candidates(
                item.question, rewritten.intent_summary, candidates, top_k, activity,
            )
            documents_by_id = {
                candidate["document"].metadata["product_id"]: candidate["document"].page_content
                for candidate in candidates
            }
            contexts = [documents_by_id[product["product_id"]] for product in reranked]

        answer = answer_chain.invoke({"context": "\n\n".join(contexts), "question": item.question})
        samples.append({
            "question_id": item.question_id,
            "query_type": item.query_type,
            "question": item.question,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": item.ground_truth,
        })
    return samples

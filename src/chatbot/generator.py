# 검색된 문맥에 번호 부여
# get_llm()의 with_structured_output을 통해 인라인 인용 및 검증된 출처 목록 생성

import re

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from shared.core.vector_store import get_llm
from chatbot.retriever import retrieve_policy_chunks
from chatbot.schemas import CitedAnswerOutput

NO_EVIDENCE_ANSWER = "제공된 사내 규정에서 관련 내용을 찾을 수 없습니다."
INLINE_CITATION = re.compile(r"\[(\d+)\]")

# 시스템 프롬프트: 문맥 밖 내용으로 답하지 않도록(환각 방지) 근거 기반 답변 + 인용 규칙을 강제
# {context} 자리에 _format_numbered_context()로 만든 번호 붙은 문맥이 들어감
SYSTEM_PROMPT = """당신은 사내 규정을 안내하는 AI 어시스턴트입니다.
반드시 아래 제공된 [참고 규정 문맥]에 포함된 사실만을 근거로 답변하세요.

[작성 규칙]
1. 문맥에 근거가 전혀 없다면 추측하지 말고 answer에 "제공된 사내 규정에서 관련 내용을 찾을 수 없습니다."라고 작성하고 cited_numbers는 빈 리스트([])로 반환하세요.
2. 답변 문장 끝에는 반드시 근거가 된 문맥 번호를 [1][2]처럼 각각 대괄호로 표기하세요.
3. 실제 인용한 문맥 번호만 cited_numbers에 정수로 포함하세요

[참고 규정 문맥]
{context}
"""

def _format_numbered_context(docs: list[Document]) -> str:
    """검색된 청크에 [1], [2] ... 번호를 붙여 하나의 문맥 문자열로 합침"""
    blocks = []
    for i, doc in enumerate(docs, start=1):  # 사람이 읽는 번호이므로 1부터 시작
        meta = doc.metadata
        # 번호와 함께 출처 정보를 헤더로 붙여, LLM이 어떤 문서의 내용인지 알 수 있게 함
        header = f"[{i}] (문서: {meta.get('doc_id')}, 부서: {meta.get('department')}, 페이지: {meta.get('page')})"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)  # 청크 사이를 빈 줄로 구분

def ask_policy_chatbot(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> dict:
    """검색 -> 문맥 주입 -> LLM 모델 구조화 생성 -> 출처 후처리를 수행"""
    # 1) 검색: 부서 필터 + 유사도 임계치를 통과한 청크만 가져옴
    docs = retrieve_policy_chunks(question, department, top_k, score_threshold)
    no_evidence = {
        "question": question,
        "answer": NO_EVIDENCE_ANSWER,
        "citations": [],
        "retrieved_count": len(docs),
    }
    # 검색 결과가 없으면 LLM을 호출하지 않고 바로 반환 (불필요한 비용·환각 방지)
    if not docs:
        return no_evidence

    # 2) 프롬프트 구성: system(규칙 + 문맥) + human(사용자 질문)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    # 3) 구조화 출력: LLM 응답을 자유 텍스트가 아닌 CitedAnswerOutput(Pydantic) 객체로 받음
    structured_llm = get_llm().with_structured_output(CitedAnswerOutput)
    chain = prompt | structured_llm  # LCEL: 프롬프트 → LLM 순서로 연결

    # 템플릿 변수({context}, {question})를 채워 체인 실행
    result: CitedAnswerOutput = chain.invoke({
        "context": _format_numbered_context(docs),
        "question": question,
    })

    # 본문의 인용과 구조화 출력이 일치하며 실제 문맥을 가리키는지 확인한다.
    cited_numbers = list(dict.fromkeys(int(value) for value in INLINE_CITATION.findall(result.answer)))
    if (
        not cited_numbers
        or set(cited_numbers) != set(result.cited_numbers)
        or any(not 1 <= number <= len(docs) for number in cited_numbers)
    ):
        return no_evidence

    citations = []
    for num in cited_numbers:
        meta = docs[num - 1].metadata
        citations.append({
            "ref_number": num,
            "doc_id": meta.get("doc_id"),
            "department": meta.get("department"),
            "page": meta.get("page"),
        })

    return {
        "question": question,
        "answer": result.answer,
        "citations": citations,
        "retrieved_count": len(docs),  # 검색된 청크 수 (인용 수와 다를 수 있음)
    }

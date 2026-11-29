# 검색된 문맥에 번호 부여
# get_llm()의 with_structured_ouput을 통해 인라인 인용 및 검증된 출처 목록 생성

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm
from chatbot.retriever import retrieve_policy_chunks
from chatbot.schemas import CitedAnswerOutput

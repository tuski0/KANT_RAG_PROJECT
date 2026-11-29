# 문서를 로딩하고 청킹 파라미터에 따른 분할 결과 비교
# 각 청크에 메타데이터 & SHA-256 해시 부여

import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from shared.core.exceptions import NotFoundException
from shared.core.logger import get_logger
from chatbot.schemas import PolicyMetadata

logger = get_logger(__name__)

def compute_sha256(text: str) -> str:
    """텍스트의 SHA-256 해시(16진수 문자열)를 반환.
    내용이 같으면 해시도 같으므로, 증분 인덱싱 시 변경된 청크만 골라내는 데 사용."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_document(file_path: str) -> list[Document]:
    """파일 확장자에 맞는 로더로 문서를 읽어 Document 리스트로 반환."""
    path = Path(file_path)
    if not path.exists():
        raise NotFoundException(f"지정한 문서를 찾을 수 없음 : {file_path}")
    # .pdf → PyPDFLoader (페이지마다 Document 1개, metadata에 "page" 포함)
    # 그 외 → TextLoader (파일 전체가 Document 1개)
    loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
    return loader.load()

def preview_chunking(file_path: str, small_size: int, large_size: int, overlap: int) -> dict:
    """청킹 사이즈에 따른 분할 품질 차이를 비교"""
    raw_docs = load_document(file_path)
    # 분할 우선순위: 문단 → 줄 → 문장 → 단어 → 글자
    # 앞 구분자로 나눠도 chunk_size를 넘으면 다음 구분자로 더 잘게 나눔
    seps = ["\n\n", "\n", ". ", " ", ""]

    # 작은 청크: 검색 정밀도↑, 문맥↓ (overlap은 최대 20자로 제한)
    small_chunks = RecursiveCharacterTextSplitter(
        chunk_size=small_size, chunk_overlap=min(20, overlap), separators=seps
    ).split_documents(raw_docs)

    # 큰 청크: 문맥 보존↑, 검색 정밀도↓
    large_chunks = RecursiveCharacterTextSplitter(
        chunk_size=large_size, chunk_overlap=overlap, separators=seps
    ).split_documents(raw_docs)

    # 전략별 청크 개수와 첫 번째 청크 샘플을 반환해 비교
    return {
        "small_strategy": {"chunk_size": small_size, "count": len(small_chunks), "sample": small_chunks[0].page_content if small_chunks else ""},
        "large_strategy": {"chunk_size": large_size, "count": len(large_chunks), "sample": large_chunks[0].page_content if large_chunks else ""},
    }


def split_and_enrich(file_path: str, doc_id: str, department: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """문서를 재귀적으로 청킹하고 표준 메타데이터를 주입"""
    raw_docs = load_document(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,  # 인접 청크끼리 겹치는 글자 수 (경계에서 문맥이 끊기는 것 방지)
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    enriched: list[Document] = []

    for chunk in chunks:
        # 앞뒤 공백 제거 후 빈 청크는 건너뜀
        text = chunk.page_content.strip()
        if not text:
            continue
        # 빈 청크를 건너뛴 뒤에 번호를 매겨야 chunk_index가 0, 1, 2… 로 끊김 없이 이어짐
        idx = len(enriched)
        # PolicyMetadata 스키마로 메타데이터를 검증·표준화
        meta = PolicyMetadata(
            doc_id = doc_id,
            department=department,
            page=chunk.metadata.get("page", 0) + 1,  # PyPDFLoader의 page는 0부터 시작 → 사람이 보는 1부터로 변환
            chunk_index=idx,  # 문서 내 청크 순번
            content_hash=compute_sha256(text),  # 내용 해시 (중복/변경 감지용)
        )
        # 벡터DB에 저장할 수 있도록 메타데이터를 dict로 변환해 Document에 담음
        enriched.append(Document(page_content=text, metadata=meta.model_dump()))

    return enriched

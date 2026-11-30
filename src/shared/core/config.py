# 환경 변수(.env) 기반 애플리케이션 전역 설정
# 다른 모듈에서는 `from shared.core.config import settings`로 가져와 사용

import os
from dotenv import load_dotenv

# 프로젝트 루트의 .env 파일을 읽어 os.environ에 등록 (이미 설정된 시스템 환경변수는 덮어쓰지 않음)
load_dotenv()

class Settings:
    """os.getenv(키, 기본값): 환경 변수가 없으면 기본값을 사용"""

    # LLM 모델 설정
    API_KEY: str = os.getenv("OPENAI_API_KEY", "")  # 비밀키는 코드에 하드코딩하지 말고 .env로 관리
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")  # 청크/질문 벡터화 모델
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER","openai")  # init_chat_model의 model_provider 값
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-5-mini")   # 답변 생성용 채팅 모델
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "low")  # 추론 모델의 사고량 (low/medium/high)


    # PostgreSQL 접속 정보
    # 형식: postgresql+<드라이버>://<사용자>:<비밀번호>@<호스트>:<포트>/<DB명>
    # 기본값은 docker-compose.yml의 db 서비스 설정과 일치
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/rag_db"
    )
    VECTOR_STORE_BACKEND: str = os.getenv("VECTOR_STORE_BACKEND", "pgvector").strip().lower()

    # 도메인별 컬렉션 분리 (같은 테이블 안에서 컬렉션 이름으로 데이터를 구분)
    CHATBOT_COLLECTION: str = os.getenv("CHATBOT_COLLECTION", "company_policies")   # 실습 1: 사내 규정
    RECOMMEND_COLLECTION: str = os.getenv("RECOMMEND_COLLECTION", "product_catalog")  # 실습 2: 상품 카탈로그

# 모듈 임포트 시 한 번만 생성되는 싱글톤 설정 객체
settings = Settings()

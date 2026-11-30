# FastAPI 애플리케이션 엔트리포인트
# 앱 생명주기(lifespan) 관리, 전역 예외 핸들러 등록, 도메인별 라우터 연결을 담당

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from chatbot.router import router as chatbot_router
from evaluation.router import router as evaluation_router
from recommend.router import router as recommend_router
from shared.core.config import settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store

logger = get_logger("app.main")


def _prepare_sample_data() -> None:
    """실습용 사내 규정 샘플 문서(data/*.txt)를 생성.
    문단 사이를 빈 줄(\\n\\n)로 구분해 두어, 청킹 시 문단 단위로 먼저 나뉘도록 함."""
    data_dir = Path("data")  # 실행 위치(작업 디렉터리) 기준 상대 경로
    data_dir.mkdir(exist_ok=True)  # 이미 있으면 그대로 사용
    samples = {
        "hr_policy.txt": (
            "제1조(연차휴가) 입사 1년 미만 근로자는 1개월 개근 시 1일의 유급휴가가 발생한다.\n\n"
            "제2조(재택근무) 주 2회까지 팀장 승인 하에 원격 근무를 신청할 수 있으며, 코어타임은 10:00~16:00이다."
        ),
        "security_guide.txt": (
            "제10조(VPN 접속) 외부 네트워크에서 사내 Git 저장소 접근 시 반드시 사내 VPN(오류코드 E-401 발생 시 인증서 재발급)을 사용해야 한다.\n\n"
            "제11조(API 키 관리) 소스 코드 내에 OPENAI_API_KEY 등 비밀키를 하드코딩하는 행위는 엄격히 금지된다."
        ),
    }
    for filename, sample in samples.items():
        path = data_dir / filename
        if not path.exists():
            path.write_text(sample, encoding="utf-8")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작/종료 시점에 실행할 작업을 정의.
    yield 이전 = 서버 시작 시 1회 실행, yield 이후 = 서버 종료 시 1회 실행."""
    logger.info("애플리케이션 시작: 샘플 데이터 및 %s 컬렉션 준비 중...", settings.VECTOR_STORE_BACKEND)
    _prepare_sample_data()
    # PGVector 인스턴스를 미리 생성 → 테이블/컬렉션이 없으면 자동 생성되고,
    # DB 연결 문제를 첫 요청이 아닌 서버 시작 시점에 바로 발견할 수 있음
    get_vector_store(settings.CHATBOT_COLLECTION)    # 실습 1: 사내 규정 챗봇
    get_vector_store(settings.RECOMMEND_COLLECTION)  # 실습 2: 상품 추천
    logger.info("애플리케이션 준비 완료.")
    yield  # 이 지점에서 서버가 요청을 처리
    logger.info("애플리케이션 종료.")

# FastAPI 앱 인스턴스 (title/description/version은 Swagger UI(/docs)에 표시됨)
app = FastAPI(
    title="엔터프라이즈 RAG 통합 실습 API",
    description="1) 사내 규정 챗봇 / 2) 네이버 쇼핑 하이브리드 추천 / 3) RAGAS 평가 시스템",
    version="1.0.0",
    lifespan=lifespan,
)

# 비즈니스 예외 / 요청 검증 오류 / 미처리 예외를 APIResponse 형식으로 응답하도록 등록
register_exception_handlers(app)

app.include_router(chatbot_router)
app.include_router(recommend_router)
app.include_router(evaluation_router)

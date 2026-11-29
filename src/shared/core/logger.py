# 전역 로거 포맷 및 로그 레벨 설정
# 이 모듈이 처음 임포트될 때 basicConfig가 실행되어 앱 전체 로그 설정이 적용됨

import os
import logging
from dotenv import load_dotenv

load_dotenv()

# .env의 LOGGING_MODE=debug 이면 DEBUG 레벨까지 출력, 그 외에는 INFO 이상만 출력
log_mode = os.getenv("LOGGING_MODE", "info").lower()
log_level = logging.DEBUG if log_mode == "debug" else logging.INFO

# 출력 예: 2026-11-30 10:00:00 [INFO] chatbot.retriever (retriever.py:35) - 질의 검색 완료 ...
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=log_level,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    # force=True: 루트 로거에 이미 핸들러가 있어도(uvicorn 등 다른 라이브러리가 먼저 설정한 경우)
    # 기존 핸들러를 제거하고 위 설정을 강제로 적용. False면 기존 설정이 있을 때 basicConfig가 무시됨
    force=True,
)

def get_logger(name: str | None = None) -> logging.Logger:
    """이름별 로거를 반환. 보통 get_logger(__name__)으로 호출해 로그에 모듈 경로가 표시되게 함"""
    logger_name = name or os.getenv("LOGGER_NAME", "rag-api")  # 이름 미지정 시 기본 로거명 사용
    return logging.getLogger(logger_name)

# 이름 지정 없이 바로 쓸 수 있는 기본 로거
logger = get_logger()

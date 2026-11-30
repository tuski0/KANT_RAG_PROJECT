# 전역 예외 핸들러
# 어떤 예외가 발생해도 클라이언트는 항상 동일한 APIResponse 형식(success=False)의 JSON을 받도록 통일

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse

logger = get_logger(__name__)

def register_exception_handlers(app: FastAPI) -> None:
    """FastAPI 앱에 예외 타입별 핸들러를 등록 (main.py에서 1회 호출)"""

    # 1) 직접 정의한 비즈니스 예외 (NotFoundException, BadRequestException 등)
    @app.exception_handler(SharedException)
    async def shared_exception_handler(request: Request, exc: SharedException):
        # 예상 가능한 예외이므로 warning 레벨로 기록
        logger.warning("비즈니스 예외 [%s]: %s (path: %s)", exc.error_code, exc.message, request.url.path)
        response_dto = APIResponse.fail(code=exc.error_code, message=exc.message, errors=exc.errors)
        # mode="json": datetime 등을 JSON 직렬화 가능한 형태(문자열)로 변환
        return JSONResponse(status_code=exc.status_code, content=response_dto.model_dump(mode="json"))

    # 2) 요청 바디/파라미터가 Pydantic 스키마 검증에 실패한 경우 (타입 불일치, ge/le 범위 초과 등)
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        # FastAPI 기본 오류 목록을 {"필드명": ["오류 메시지", ...]} 형태로 변환
        errors_map: dict[str, list[str]] = {}
        for err in exc.errors():
            # loc 예: ("body", "top_k") → "body"는 빼고 "top_k"만 남김 (중첩 필드는 "a.b" 형태)
            loc = ".".join(str(item) for item in err["loc"] if item != "body")
            # 특정 필드가 아닌 바디 전체 오류(예: JSON 형식 오류)는 non_field_errors로 분류
            errors_map.setdefault(loc or "non_field_errors", []).append(err["msg"])

        response_dto = APIResponse.fail(
            code="REQUEST_VALIDATION_ERROR",
            message="요청 입력값 검증에 실패했습니다.",
            errors=errors_map,
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=response_dto.model_dump(mode="json"))

    # 3) 위에서 처리되지 않은 모든 예외 (최후의 안전망)
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        # logger.exception: 스택 트레이스까지 함께 기록 (디버깅용)
        logger.exception("미처리 시스템 오류 발생 (path: %s): %s", request.url.path, exc)
        # 클라이언트에는 내부 오류 상세를 노출하지 않고 일반 메시지만 전달 (보안)
        response_dto = APIResponse.fail(
            code="INTERNAL_SERVER_ERROR",
            message="서버 내부 오류가 발생했습니다. 관리자에게 문의해주세요.",
        )
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=response_dto.model_dump(mode="json"))

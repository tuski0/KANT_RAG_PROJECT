# 도메인 비즈니스 예외 클래스 정의
# 여기서 정의한 예외를 raise하면 exception_handlers.py의 전역 핸들러가 APIResponse 형식으로 변환해 응답

from typing import Generic, TypeVar
from fastapi import status

# errors 필드에 담길 세부 오류 데이터의 타입 (dict, list 등 상황에 맞게 지정)
T = TypeVar("T")

class SharedException(Exception, Generic[T]):
    """모든 애플리케이션 예외의 공통 부모 클래스"""

    def __init__(
        self,
        message: str,                                    # 사용자에게 보여줄 오류 메시지
        status_code: int = status.HTTP_400_BAD_REQUEST,  # HTTP 응답 상태 코드
        error_code: str = "BAD_REQUEST",                 # 클라이언트가 분기 처리할 비즈니스 오류 코드
        errors: T | None = None                          # 필드별 오류 등 세부 정보 (선택)
    ):
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.errors: T | None = errors
        super().__init__(message)  # str(exc) 시 message가 출력되도록 부모에 전달

class BadRequestException(SharedException[T]):
    """400 - 잘못된 요청 (입력값이 비즈니스 규칙에 맞지 않을 때)"""
    def __init__(self, message: str, error_code: str = "BAD_REQUEST", errors : T | None = None):
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST, error_code=error_code, errors=errors)

class NotFoundException(SharedException[None]):
    """404 - 요청한 리소스(문서 파일 등)를 찾을 수 없을 때. 세부 오류(errors)는 사용하지 않음"""
    def __init__(self, message: str = "리소스를 찾을 수 없음", error_code: str = "NOT_FOUND"):
        super().__init__(message=message, status_code=status.HTTP_404_NOT_FOUND, error_code=error_code, errors=None)

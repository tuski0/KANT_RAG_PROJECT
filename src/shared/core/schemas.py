# 모든 엔드포인트의 응답을 표준화하는 제네릭 APIResponse[T] 스키마
# 성공/실패와 관계없이 항상 같은 필드 구조로 응답 → 클라이언트가 일관되게 처리 가능

from datetime import datetime, timezone
from typing import Any, Generic, TypeVar
from pydantic import BaseModel, Field

# data 필드에 담길 실제 응답 데이터의 타입 (예: APIResponse[dict], APIResponse[list[str]])
T = TypeVar("T")

class APIResponse(BaseModel, Generic[T]):
    success: bool = Field(description="처리 성공/실패 여부")
    code: str | None = Field(None, description="비즈니스 식별 코드 ( 성공 시 O, 실패 시 에러 코드)")
    message: str | None = Field(None, description="성공 또는 실패 시 설명")
    errors: dict[str, list[str]] | list[str] | Any | None = Field(None, description="실패 시 세부 오류 내용")
    data: T | None = Field(None, description="성공 시 응답 데이터")
    # default_factory: 객체가 생성될 때마다 함수를 호출해 현재 시각을 기록
    # (default=datetime.now()로 쓰면 클래스 정의 시점의 시각 하나로 고정되어 버림)
    responsed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="응답 날짜시간(UTC)"
    )

    @classmethod
    def ok(
        cls,
        data: T | None = None,
        message: str = "요청이 성공적으로 처리됨",
        code: str = "OK",
    ) -> "APIResponse[T]":
        """성공 응답 생성 헬퍼. 사용 예: APIResponse.ok(data=result, message="완료")"""
        return cls(success=True, code=code, message=message, errors=None, data=data)

    @classmethod
    def fail(
        cls,
        message: str,
        code: str = "BAD_REQUEST",
        errors: dict[str, list[str]] | list[str] | Any | None = None,
    ) -> "APIResponse[None]":
        """실패 응답 생성 헬퍼. 주로 exception_handlers.py에서 사용 (data는 항상 None)"""
        return cls(success=False, code=code, message=message, errors=errors, data=None)

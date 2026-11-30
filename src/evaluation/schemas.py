from typing import Literal

from pydantic import BaseModel, Field


PipelineMode = Literal["vector_only", "hybrid_rerank"]
QueryType = Literal["exact_keyword", "single_hop", "multi_hop"]
METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


class EvalQAItem(BaseModel):
    question_id: str
    query_type: QueryType
    question: str
    ground_truth: str
    category: str | None = None
    max_budget: int | None = None
    activity_keywords: list[str] = Field(default_factory=list)


class RunEvaluationRequest(BaseModel):
    pipeline_mode: PipelineMode = "hybrid_rerank"
    score_threshold_for_failure: float = Field(default=0.7, ge=0, le=1)


class RegressionCompareRequest(BaseModel):
    top_k: int = Field(default=3, ge=1, le=5)

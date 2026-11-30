from fastapi import APIRouter

from evaluation.dataset_builder import load_golden_dataset
from evaluation.regression_service import evaluate_single_pipeline, run_regression_comparison
from evaluation.schemas import EvalQAItem, RegressionCompareRequest, RunEvaluationRequest
from shared.core.schemas import APIResponse


router = APIRouter(prefix="/v1/evaluations", tags=["[실습 3] RAGAS 정량 평가"])


@router.get("/dataset", response_model=APIResponse[list[EvalQAItem]])
def get_golden_dataset_endpoint():
    return APIResponse.ok(data=load_golden_dataset())


@router.post("/run", response_model=APIResponse[dict])
def run_evaluation_endpoint(req: RunEvaluationRequest):
    return APIResponse.ok(data=evaluate_single_pipeline(req.pipeline_mode, req.score_threshold_for_failure))


@router.post("/regression", response_model=APIResponse[dict])
def run_regression_endpoint(req: RegressionCompareRequest):
    return APIResponse.ok(data=run_regression_comparison(req.top_k))

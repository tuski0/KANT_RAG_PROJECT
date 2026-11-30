from statistics import mean

from evaluation.dataset_builder import collect_pipeline_outputs, load_golden_dataset
from evaluation.failure_analyzer import diagnose_sample_failure
from evaluation.metrics_runner import run_ragas_metrics
from evaluation.schemas import METRIC_NAMES, PipelineMode


def _average_metrics(samples: list[dict]) -> dict[str, float | None]:
    averages = {}
    for metric in METRIC_NAMES:
        scores = [sample[metric] for sample in samples if sample[metric] is not None]
        averages[metric] = round(mean(scores), 4) if scores and len(scores) == len(samples) else None
    return averages


def evaluate_single_pipeline(pipeline_mode: PipelineMode, threshold: float) -> dict:
    samples = collect_pipeline_outputs(pipeline_mode, load_golden_dataset())
    scored = run_ragas_metrics(samples)
    return {
        "pipeline_mode": pipeline_mode,
        "average_metrics": _average_metrics(scored),
        "sample_details": [diagnose_sample_failure(sample, threshold) for sample in scored],
    }


def run_regression_comparison(top_k: int) -> dict:
    qa_items = load_golden_dataset()
    baseline = collect_pipeline_outputs("vector_only", qa_items, top_k)
    improved = collect_pipeline_outputs("hybrid_rerank", qa_items, top_k)
    scored = run_ragas_metrics(baseline + improved)
    baseline_scores = _average_metrics(scored[:len(baseline)])
    improved_scores = _average_metrics(scored[len(baseline):])

    deltas = {}
    for metric in METRIC_NAMES:
        before, after = baseline_scores[metric], improved_scores[metric]
        deltas[metric] = round(after - before, 4) if before is not None and after is not None else None

    return {
        "baseline_vector_only": baseline_scores,
        "improved_hybrid_rerank": improved_scores,
        "improvement_delta": deltas,
        "regression_passed": all(delta is not None and delta >= -0.02 for delta in deltas.values()),
    }

from math import isfinite

from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from evaluation.schemas import METRIC_NAMES
from shared.core.vector_store import get_embeddings, get_llm


def run_ragas_metrics(samples: list[dict]) -> list[dict]:
    fields = ("question", "contexts", "answer", "ground_truth")
    dataset = Dataset.from_dict({field: [sample[field] for sample in samples] for field in fields})
    result = evaluate(
        dataset=dataset,
        metrics=[ContextPrecision(), ContextRecall(), Faithfulness(), AnswerRelevancy()],
        llm=LangchainLLMWrapper(get_llm(), bypass_temperature=True, bypass_n=True),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        raise_exceptions=False,
        show_progress=False,
    )

    scored_samples = []
    for sample, scores in zip(samples, result.scores, strict=True):
        metrics = {}
        for metric in METRIC_NAMES:
            score = scores[metric]
            metrics[metric] = round(float(score), 4) if isfinite(score) else None
        scored_samples.append({**sample, **metrics})
    return scored_samples

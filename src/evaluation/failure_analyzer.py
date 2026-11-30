from evaluation.schemas import METRIC_NAMES


def diagnose_sample_failure(sample: dict, threshold: float) -> dict:
    if any(sample[metric] is None for metric in METRIC_NAMES):
        failure_type = "EVALUATION_ERROR"
        prescription = "평가 지표를 계산하지 못했습니다. RAGAS와 모델 호출 로그를 확인하세요."
    elif sample["context_recall"] < threshold:
        failure_type = "RETRIEVAL_FAILURE"
        prescription = "정답 근거가 검색에서 누락됐습니다. BM25 가중치와 카테고리·예산 필터를 점검하세요."
    elif sample["context_precision"] < threshold:
        failure_type = "RETRIEVAL_FAILURE"
        prescription = "상위 검색 결과의 관련성이 낮습니다. 리랭킹에서 모델코드와 세부 스펙을 우선 비교하세요."
    elif sample["faithfulness"] < threshold:
        failure_type = "HALLUCINATION_FAILURE"
        prescription = "답변에 문맥으로 확인할 수 없는 주장이 있습니다. 답변 프롬프트의 근거 제한을 점검하세요."
    elif sample["answer_relevancy"] < threshold:
        failure_type = "IRRELEVANT_ANSWER"
        prescription = "답변이 질문의 핵심에서 벗어났습니다. 질의 변환과 답변 프롬프트에 요구 조건을 명시하세요."
    else:
        failure_type = "PASS"
        prescription = "검색과 생성 지표가 모두 기준치를 충족했습니다."

    return {**sample, "failure_type": failure_type, "prescription": prescription}

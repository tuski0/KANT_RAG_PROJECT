# KANT Chapter 4 RAG 실습

FastAPI, LangChain, PostgreSQL·PGVector를 사용해 사내 규정 챗봇과 상품 추천을 구현하고, RAGAS로 두 상품 검색 방식의 품질을 비교합니다.

## 실행 방법

저장소 루트에서 Python 3.13, `uv`, Docker를 사용합니다.

```bash
docker compose up -d --wait db
uv sync --locked
```

OpenAI API 키를 환경 변수 `OPENAI_API_KEY`로 설정하거나 Git에서 제외된 `.env`에 넣습니다. 기본값은 `gpt-5-mini`, `text-embedding-3-small`, `REASONING_EFFORT=low`입니다. PostgreSQL 접속 정보는 필요에 따라 `DATABASE_URL`로 설정할 수 있습니다.

```bash
uv run --locked uvicorn main:app --app-dir src
```

서버 시작 시 사내 규정 샘플 파일과 두 벡터 컬렉션이 준비됩니다. [Swagger UI](http://127.0.0.1:8000/docs)에서 요청을 실행할 수 있습니다. 채팅 모델은 `LLM_PROVIDER`와 `LLM_MODEL`로 선택합니다. 해당 제공자의 LangChain 연동 패키지와 인증 환경 변수가 필요합니다.

벡터 백엔드 기본값은 `pgvector`입니다. 아래처럼 `VECTOR_STORE_BACKEND=memory`를 지정하면 같은 API를 PostgreSQL 없이 실행할 수 있습니다. 메모리 모드의 문서와 상품은 서버를 다시 시작하면 새로 적재해야 합니다.

```bash
VECTOR_STORE_BACKEND=memory uv run --locked uvicorn main:app --app-dir src
```

## 실행 순서

아래 요청은 `http://127.0.0.1:8000`을 기준으로 합니다. `POST` 요청은 `Content-Type: application/json`을 사용합니다.

| 범위 | 요청 | 본문 및 확인할 결과 |
| --- | --- | --- |
| 공통 인프라 | `POST /v1/chatbot/ask` | `{"top_k":0}`으로 HTTP 422와 `REQUEST_VALIDATION_ERROR`를 확인합니다. |
| 사내 규정 챗봇 | `POST /v1/chatbot/chunks/preview` | `{}`로 작은 청크와 큰 청크의 개수 및 샘플을 비교합니다. |
| 사내 규정 챗봇 | `POST /v1/chatbot/documents/index` | `{}`로 첫 적재를 실행하고, 같은 요청의 `skipped_chunks`를 확인합니다. |
| 사내 규정 챗봇 | `POST /v1/chatbot/ask` | `{}`로 재택근무 코어타임과 인용 출처를 확인합니다. 근거가 없는 질문에는 안내 문구와 `citations: []`가 반환됩니다. |
| 상품 추천 | `POST /v1/recommend/catalog/sync` | `{}`로 상품 1,000건을 100건씩 적재하고, 같은 요청에서 1,000건이 스킵되는지 확인합니다. |
| 상품 추천 | `POST /v1/recommend/search/hybrid` | `{}`로 기본 모델코드 순위를 확인합니다. `category`와 `max_budget`을 지정하면 해당 카테고리에서 가격 상한 이하를 검색합니다. |
| 상품 추천 | `POST /v1/recommend/personalized` | `{}`로 예시 활동 로그를 적용한 질의 변환, 한 줄 스펙, 추천 사유를 확인합니다. |
| RAGAS 평가 | `GET /v1/evaluations/dataset` | 상품 카탈로그에서 작성한 Golden QA 3건을 조회합니다. |
| RAGAS 평가 | `POST /v1/evaluations/run` | `{"pipeline_mode":"vector_only","score_threshold_for_failure":0.75}`로 4대 지표와 문항별 실패 진단을 확인합니다. |
| 회귀 검증 | `POST /v1/evaluations/regression` | `{"top_k":3}`으로 `vector_only`와 `hybrid_rerank`의 지표, 개선 폭, 통과 여부를 확인합니다. |

평가에서는 두 검색 방식에 같은 답변 생성 모델과 프롬프트를 사용합니다. `regression_passed`는 네 지표가 모두 계산됐고 하이브리드의 평균 점수가 지표별로 0.02를 초과해 하락하지 않았을 때 `true`입니다.

모델코드 전체가 일치하는 후보를 먼저 보여주고, 각 후보군 안에서는 가중치 RRF로 정렬합니다. 카테고리와 예산은 BM25와 벡터 검색 모두에 적용합니다.

## 실행 증빙

빈 PGVector DB에서 서버를 시작한 뒤 Swagger UI(`/docs`)의 **Try it out → Execute**로 각 엔드포인트를 실행한 화면입니다. 각 캡처에는 요청 본문, cURL, 응답 코드, 응답 본문이 함께 보입니다. 검증에 사용한 OpenAI 프로젝트는 `gpt-5-mini` 접근 권한이 없어 챗봇 답변 생성, 개인화 추천, RAGAS 실행에는 `LLM_MODEL=gpt-6-luna`를 사용했습니다.

### 서버 로그

lifespan 초기화, 규정 문서 1차 적재 후 2차 스킵, 상품 100건 단위 배치 적재 로그입니다. `/docs` 접근과 외부 HTTP 요청 줄은 제외했습니다.

![uvicorn 서버 로그](docs/evidence/swagger/00-server-log.png)

### 공통 인프라

`{"top_k":0}`을 보내면 HTTP 422와 `APIResponse.fail` 형식의 필드별 오류가 반환됩니다.

![POST /v1/chatbot/ask 422](docs/evidence/swagger/01-validation-422.png)

### 실습 1 · 사내 규정 챗봇

**청킹 비교** — 작은 청크(100자) 2개, 큰 청크(500자) 1개

![POST /v1/chatbot/chunks/preview](docs/evidence/swagger/02-chunks-preview.png)

**증분 적재 1차** — `inserted_chunks: 1`

![POST /v1/chatbot/documents/index 1차](docs/evidence/swagger/03-index-first.png)

**증분 적재 2차** — 같은 문서를 다시 보내면 `skipped_chunks: 1`

![POST /v1/chatbot/documents/index 2차](docs/evidence/swagger/04-index-second.png)

**출처 포함 답변** — 답변의 `[1]`과 `citations`가 대응

![POST /v1/chatbot/ask 인용 답변](docs/evidence/swagger/05-ask-cited.png)

**근거 없는 질문** — 검색 문맥이 있어도 지정 문구와 `citations: []` 반환

![POST /v1/chatbot/ask 근거 없음](docs/evidence/swagger/06-ask-no-evidence.png)

### 실습 2 · 하이브리드 상품 추천

**카탈로그 동기화 1차** — 1,000건 적재

![POST /v1/recommend/catalog/sync 1차](docs/evidence/swagger/07-catalog-sync-first.png)

**카탈로그 동기화 2차** — 1,000건 스킵

![POST /v1/recommend/catalog/sync 2차](docs/evidence/swagger/08-catalog-sync-second.png)

**하이브리드 검색** — `16ZD90SP-KR0193`이 1위(`exact_model_match: true`)

![POST /v1/recommend/search/hybrid](docs/evidence/swagger/09-hybrid-model-code.png)

**개인화 추천** — 활동 로그 기반 키워드·시맨틱 질의 변환, 1줄 스펙, 추천 사유

![POST /v1/recommend/personalized](docs/evidence/swagger/10-personalized.png)

### 실습 3 · RAGAS 평가 및 회귀 검증

**Golden QA 조회** — `exact_keyword`, `single_hop`, `multi_hop` 3건

![GET /v1/evaluations/dataset](docs/evidence/swagger/11-eval-dataset.png)

**vector_only 평가** — `QA-003`에서 `RETRIEVAL_FAILURE`와 처방 확인

![POST /v1/evaluations/run vector_only](docs/evidence/swagger/12-eval-run-vector-only.png)

**회귀 검증** — 네 지표 모두 향상, `regression_passed: true`

| 지표 | `vector_only` | `hybrid_rerank` | 개선 폭 |
| --- | ---: | ---: | ---: |
| Context Precision | 0.8611 | 1.0000 | +0.1389 |
| Context Recall | 0.6667 | 1.0000 | +0.3333 |
| Faithfulness | 0.7667 | 0.8778 | +0.1111 |
| Answer Relevancy | 0.4690 | 0.6070 | +0.1380 |

![POST /v1/evaluations/regression](docs/evidence/swagger/13-eval-regression.png)

RAGAS 점수는 LLM 채점이라 실행마다 조금씩 달라집니다.

### 추가 시나리오 (HTTP 응답 발췌)

Swagger 캡처 외에 추가로 검증한 시나리오입니다. 가상 규정의 코어타임을 수정하자 변경 청크 1개가 적재되고 미변경 청크 1개는 스킵됐으며 기존 청크 1개는 제거됐습니다. 상품 검색에서는 `TS4-US-AMZ`로 복합 모델군을 검색했고, `16ZD90SP-KR0193`은 예산 상한 1,500,000원에서 포함되고 상한을 1원 낮추면 제외됐습니다.

![규정 개정 증분 갱신과 근거 부족 응답](docs/evidence/02-chatbot.png)

![베이스 모델코드 검색과 카테고리·예산 경계값](docs/evidence/03-recommend.png)

## 로컬 테스트

메모리 백엔드에서 모의 임베딩으로 청크 교체, 잘못된 인용 차단, 모델코드와 예산 경계값을 재현합니다.

```bash
PYTHONPATH=src uv run --locked python -m unittest discover -s tests -v
```

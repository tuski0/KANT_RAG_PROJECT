from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from chatbot.generator import NO_EVIDENCE_ANSWER
from chatbot.schemas import CitedAnswerOutput
from main import app
from shared.core.config import settings
from shared.core.vector_store import _get_vector_store, get_collection_documents


class FixedEmbeddings(Embeddings):
    def __init__(self):
        self.indexed_texts = []

    def embed_documents(self, texts):
        self.indexed_texts.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class AdvancedTests(TestCase):
    def setUp(self):
        _get_vector_store.cache_clear()
        self.addCleanup(_get_vector_store.cache_clear)
        self.embeddings = FixedEmbeddings()
        self.enterContext(patch.object(settings, "VECTOR_STORE_BACKEND", "memory"))
        self.enterContext(patch("shared.core.vector_store.get_embeddings", return_value=self.embeddings))
        self.client = self.enterContext(TestClient(app))

    def test_reindex_keeps_unchanged_embedding_and_removes_replaced_chunk(self):
        with TemporaryDirectory() as tmp:
            policy = Path(tmp) / "policy.txt"
            first = "First policy paragraph. " + "Unchanged. " * 4
            old = "Second policy paragraph. Previous office hours are 10:00 to 16:00."
            new = "Second policy paragraph. Current office hours are 11:00 to 15:00."
            payload = {"file_path": str(policy), "chunk_size": 100, "chunk_overlap": 0}

            policy.write_text(f"{first}\n\n{old}", encoding="utf-8")
            initial = self.client.post("/v1/chatbot/documents/index", json=payload).json()["data"]
            self.assertEqual(initial["inserted_chunks"], 2)

            policy.write_text(f"{first}\n\n{new}", encoding="utf-8")
            updated = self.client.post("/v1/chatbot/documents/index", json=payload).json()["data"]
            self.assertEqual((updated["inserted_chunks"], updated["skipped_chunks"], updated["removed_chunks"]), (1, 1, 1))
            self.assertEqual(len(self.embeddings.indexed_texts), 3)
            documents = get_collection_documents(settings.CHATBOT_COLLECTION)
            self.assertEqual({doc.page_content for doc in documents}, {first.strip(), new})

    def test_invalid_inline_citation_returns_no_evidence(self):
        document = Document(page_content="코어타임은 10:00부터 16:00까지입니다.")
        llm = Mock()
        llm.with_structured_output.return_value = RunnableLambda(
            lambda _: CitedAnswerOutput(answer="코어타임은 09:00입니다. [2]", cited_numbers=[1]),
        )
        with (
            patch("chatbot.generator.retrieve_policy_chunks", return_value=[document]),
            patch("chatbot.generator.get_llm", return_value=llm),
        ):
            response = self.client.post("/v1/chatbot/ask", json={}).json()["data"]
        self.assertEqual(response["answer"], NO_EVIDENCE_ANSWER)
        self.assertEqual(response["citations"], [])

    def test_catalog_model_codes_and_inclusive_budget(self):
        base = "/v1/recommend"
        first = self.client.post(base + "/catalog/sync", json={}).json()["data"]
        repeated = self.client.post(base + "/catalog/sync", json={}).json()["data"]
        self.assertEqual(first["newly_inserted_count"], 1000)
        self.assertEqual(repeated["skipped_existing_count"], 1000)

        full = {"query": "16ZD90SP-KR0193", "max_budget": 1500000}
        matches = self.client.post(base + "/search/hybrid", json=full).json()["data"]["results"]
        self.assertEqual(matches[0]["model_code"], full["query"])
        self.assertTrue(matches[0]["exact_model_match"])
        below = self.client.post(base + "/search/hybrid", json={**full, "max_budget": 1499999}).json()["data"]["results"]
        self.assertTrue(all(hit["price"] <= 1499999 and hit["category"] == "노트북" for hit in below))
        self.assertNotIn(full["query"], {hit["model_code"] for hit in below})

        family = {"query": "TS4-US-AMZ", "category": "도킹스테이션", "bm25_weight": 1, "vector_weight": 0}
        matches = self.client.post(base + "/search/hybrid", json=family).json()["data"]["results"]
        self.assertTrue(matches)
        self.assertTrue(all(hit["model_code"].startswith("TS4-US-AMZ-") for hit in matches))

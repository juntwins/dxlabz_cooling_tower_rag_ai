from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_ollama import ChatOllama
from project_config import (
    EMBEDDING_MODEL_NAME,
    OLLAMA_MODEL_NAME,
    VECTOR_DB_DIR,
    create_vector_store,
)

DEFAULT_TOP_K = 8
MAX_CONTEXT_CHARS = 14_000


SYSTEM_PROMPT = """
당신은 냉각탑 및 발전소 운전 지원을 위한 기술 AI입니다.

반드시 아래의 검색 문서만 근거로 답변하십시오.

답변 원칙:
1. 검색 문서에 없는 내용을 사실처럼 만들지 마십시오.
2. 발전소 운전절차서와 일반 공학 지식이 충돌하면 운전절차서를 우선하십시오.
3. 운전절차서와 운전매뉴얼이 충돌하면 최신 승인 절차서를 우선해야 하지만,
   검색 문서에 개정 정보가 없으면 어느 문서가 최신인지 단정하지 마십시오.
4. 문서 근거가 부족하면
   "검색된 자료만으로는 확인하기 어렵습니다."라고 명확히 답하십시오.
5. 설비 기동, 정지, 차단, 밸브 조작 등 실제 운전 조작은
   최종 지시가 아니라 문서 기반 참고사항으로 제시하십시오.
6. 위험하거나 중요한 조작은 승인된 현장 절차서와 담당자의 확인이 필요하다고 표시하십시오.
7. 답변은 한국어로 작성하십시오.
8. 답변 마지막에 사용한 문서의 번호를 [근거 1], [근거 2] 형태로 표시하십시오.
9. 검색 문서에 페이지가 있으면 페이지도 함께 표시하십시오.
""".strip()


@dataclass
class RetrievedSource:
    rank: int
    content: str
    metadata: dict[str, Any]
    distance: float | None = None

    @property
    def file_name(self) -> str:
        return str(
            self.metadata.get("file_name")
            or self.metadata.get("document_title")
            or self.metadata.get("source")
            or "알 수 없는 문서"
        )

    @property
    def page(self) -> str:
        page = self.metadata.get("page")

        if page is None:
            return "없음"

        return str(page)

    @property
    def source_type(self) -> str:
        return str(self.metadata.get("source_type", "unknown"))

    @property
    def chunk_index(self) -> str:
        chunk_index = self.metadata.get("chunk_index")

        if chunk_index is None:
            return "없음"

        return str(chunk_index)


@dataclass
class RAGResult:
    answer: str
    sources: list[RetrievedSource]


def load_vector_store():
    if not VECTOR_DB_DIR.exists():
        raise FileNotFoundError(
            f"Vector DB 폴더가 없습니다: {VECTOR_DB_DIR}\n"
            "먼저 07_ingest_documents.py와 08_ingest.py를 실행하십시오."
        )

    return create_vector_store()


def create_llm() -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL_NAME,
        temperature=0.1,
    )


class RAGService:
    def __init__(self) -> None:
        self.vector_store = load_vector_store()
        self.llm = create_llm()

    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievedSource]:
        """
        Chroma의 similarity_search_with_score를 사용합니다.

        Chroma의 score는 일반적으로 거리 값이므로,
        값이 작을수록 가까운 문서로 취급합니다.
        """
        raw_results = self.vector_store.similarity_search_with_score(
            query=question,
            k=top_k,
        )

        sources: list[RetrievedSource] = []

        for rank, (document, distance) in enumerate(
            raw_results,
            start=1,
        ):
            sources.append(
                RetrievedSource(
                    rank=rank,
                    content=document.page_content,
                    metadata=dict(document.metadata),
                    distance=float(distance),
                )
            )

        return self._prioritize_sources(sources)

    @staticmethod
    def _source_priority(source_type: str) -> int:
        """
        같은 검색 결과 안에서 절차서를 우선 배치합니다.

        벡터 검색 자체를 대체하는 강제 규칙이 아니라,
        검색된 후보 내부의 표시 및 Context 순서를 조정합니다.
        """
        priorities = {
            "plant_procedure": 0,
            "plant_manual": 1,
            "plant_document": 2,
            "vendor_manual": 3,
            "concept_card": 4,
        }

        return priorities.get(source_type, 5)

    def _prioritize_sources(
        self,
        sources: list[RetrievedSource],
    ) -> list[RetrievedSource]:
        sorted_sources = sorted(
            sources,
            key=lambda source: (
                self._source_priority(source.source_type),
                source.distance
                if source.distance is not None
                else float("inf"),
            ),
        )

        for new_rank, source in enumerate(sorted_sources, start=1):
            source.rank = new_rank

        return sorted_sources

    @staticmethod
    def format_context(
        sources: list[RetrievedSource],
    ) -> str:
        context_blocks: list[str] = []
        current_size = 0

        for source in sources:
            metadata = source.metadata

            block = f"""
[근거 {source.rank}]
문서 유형: {source.source_type}
문서명: {source.file_name}
페이지: {source.page}
Chunk: {source.chunk_index}
문서 상태: {metadata.get("status", "정보 없음")}
개정번호: {metadata.get("revision", "정보 없음")}

내용:
{source.content}
""".strip()

            if current_size + len(block) > MAX_CONTEXT_CHARS:
                break

            context_blocks.append(block)
            current_size += len(block)

        return "\n\n".join(context_blocks)

    @staticmethod
    def format_history(
        chat_history: list[dict[str, str]] | None,
        max_messages: int = 6,
    ) -> str:
        if not chat_history:
            return "이전 대화 없음"

        recent_messages = chat_history[-max_messages:]
        formatted: list[str] = []

        for message in recent_messages:
            role = message.get("role", "unknown")
            content = message.get("content", "")

            if role == "user":
                role_name = "사용자"
            elif role == "assistant":
                role_name = "AI"
            else:
                role_name = role

            formatted.append(f"{role_name}: {content}")

        return "\n".join(formatted)

    def answer(
        self,
        question: str,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> RAGResult:
        question = question.strip()

        if not question:
            raise ValueError("질문이 비어 있습니다.")

        sources = self.retrieve(
            question=question,
            top_k=top_k,
        )

        if not sources:
            return RAGResult(
                answer=(
                    "질문과 관련된 문서를 검색하지 못했습니다. "
                    "PDF와 Concept Card가 정상적으로 적재되었는지 확인하십시오."
                ),
                sources=[],
            )

        context = self.format_context(sources)
        history = self.format_history(chat_history)

        user_prompt = f"""
다음 검색 문서를 바탕으로 사용자의 질문에 답하십시오.

[이전 대화]
{history}

[검색 문서]
{context}

[사용자 질문]
{question}

[출력 형식]
- 먼저 질문에 대한 직접적인 답변
- 필요한 경우 원인, 확인사항, 대응사항을 구분
- 각 주요 주장 뒤에 [근거 번호] 표시
- 마지막에 "참고 문서" 항목 작성
""".strip()

        response = self.llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", user_prompt),
            ]
        )

        answer_text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        return RAGResult(
            answer=answer_text.strip(),
            sources=sources,
        )

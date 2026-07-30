from __future__ import annotations

import streamlit as st

from rag_service import (
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    OLLAMA_MODEL_NAME,
    RAGResult,
    RAGService,
)


# ============================================================
# Streamlit 기본 설정
# ============================================================

st.set_page_config(
    page_title="냉각탑 운전 지원 AI",
    layout="wide",
)


# ============================================================
# 리소스 초기화
# ============================================================

@st.cache_resource(show_spinner="RAG 시스템을 불러오는 중입니다...")
def load_rag_service() -> RAGService:
    return RAGService()


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "last_sources" not in st.session_state:
        st.session_state.last_sources = []


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.last_sources = []


# ============================================================
# 화면 출력 함수
# ============================================================

def render_source_documents(
    result: RAGResult,
    expanded: bool = False,
) -> None:
    if not result.sources:
        st.info("검색된 근거 문서가 없습니다.")
        return

    with st.expander(
        f"검색된 근거 자료 {len(result.sources)}건",
        expanded=expanded,
    ):
        for source in result.sources:
            metadata = source.metadata

            st.markdown(
                f"""
### 근거 {source.rank}

- **문서명:** `{source.file_name}`
- **문서 유형:** `{source.source_type}`
- **페이지:** `{source.page}`
- **Chunk:** `{source.chunk_index}`
- **개정번호:** `{metadata.get("revision", "정보 없음")}`
- **문서 상태:** `{metadata.get("status", "정보 없음")}`
- **검색 거리:** `{source.distance:.4f}`
"""
                if source.distance is not None
                else f"""
### 근거 {source.rank}

- **문서명:** `{source.file_name}`
- **문서 유형:** `{source.source_type}`
- **페이지:** `{source.page}`
- **Chunk:** `{source.chunk_index}`
- **개정번호:** `{metadata.get("revision", "정보 없음")}`
- **문서 상태:** `{metadata.get("status", "정보 없음")}`
"""
            )

            st.text(source.content)
            st.divider()


def render_chat_history() -> None:
    for message in st.session_state.messages:
        role = message["role"]

        with st.chat_message(role):
            st.markdown(message["content"])

            if (
                role == "assistant"
                and message.get("sources")
            ):
                result = RAGResult(
                    answer=message["content"],
                    sources=message["sources"],
                )
                render_source_documents(
                    result=result,
                    expanded=False,
                )


# ============================================================
# 초기화
# ============================================================

initialize_session_state()

try:
    rag_service = load_rag_service()
except Exception as exc:
    st.error("RAG 시스템 초기화에 실패했습니다.")
    st.exception(exc)
    st.stop()


# ============================================================
# 사이드바
# ============================================================

with st.sidebar:
    st.header("시스템 설정")

    top_k = st.slider(
        label="검색 문서 수",
        min_value=3,
        max_value=15,
        value=DEFAULT_TOP_K,
        step=1,
        help="질문마다 ChromaDB에서 검색할 문서 Chunk 수입니다.",
    )

    show_sources_automatically = st.checkbox(
        label="근거 문서 자동 펼치기",
        value=False,
    )

    st.divider()

    st.subheader("현재 모델")

    st.code(
        f"""
LLM:
{OLLAMA_MODEL_NAME}

Embedding:
{EMBEDDING_MODEL_NAME}
""".strip(),
        language="text",
    )

    st.divider()

    if st.button(
        "대화 초기화",
        use_container_width=True,
        on_click=clear_chat,
    ):
        pass

    st.warning(
        "본 시스템의 답변은 운전 참고용입니다. "
        "실제 조작 전 승인된 현장 절차서와 담당자의 확인이 필요합니다."
    )


# ============================================================
# 메인 화면
# ============================================================

st.title("냉각탑 운전 지원 AI")

st.caption(
    "Concept Card, 운전매뉴얼 및 절차서에 기반하여 답변합니다."
)

render_chat_history()


# ============================================================
# 사용자 질문 처리
# ============================================================

question = st.chat_input(
    "냉각탑 운전, 이상 현상 또는 절차에 대해 질문하세요."
)

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # 현재 질문은 아직 history에 포함되어 있으므로
    # LLM에는 이전 메시지만 전달합니다.
    previous_history = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "관련 문서를 검색하고 답변을 생성하는 중입니다..."
            ):
                result = rag_service.answer(
                    question=question,
                    chat_history=previous_history,
                    top_k=top_k,
                )

            st.markdown(result.answer)

            render_source_documents(
                result=result,
                expanded=show_sources_automatically,
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": result.sources,
                }
            )

            st.session_state.last_sources = result.sources

        except Exception as exc:
            error_message = (
                "답변 생성 중 오류가 발생했습니다. "
                "Ollama 실행 상태와 Vector DB를 확인하십시오."
            )

            st.error(error_message)
            st.exception(exc)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                }
            )

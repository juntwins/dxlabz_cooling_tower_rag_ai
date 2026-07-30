from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document
from project_config import (
    COLLECTION_NAME,
    CONCEPT_CARD_DIR,
    EMBEDDING_MODEL_NAME,
    VECTOR_DB_DIR,
    create_vector_store,
)


# ============================================================
# 유틸리티
# ============================================================

def create_document_id(file_path: Path) -> str:
    """
    Concept Card 파일 경로를 기반으로 고정 ID를 생성합니다.

    같은 파일을 다시 적재하면 동일한 ID가 생성되므로
    중복 문서가 계속 증가하는 것을 방지할 수 있습니다.
    """
    raw_value = (
        f"concept_card"
        f"|{file_path.resolve()}"
    )

    return hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()


def get_scalar_value(
    content: dict[str, Any],
    keys: list[str],
    default: str,
) -> str:
    """
    YAML에서 메타데이터로 사용할 단순 문자열 값을 찾습니다.

    Chroma 메타데이터에는 dict 또는 list를 직접 저장하지 않고
    문자열, 숫자, bool 등의 단순 값만 저장하는 것이 안전합니다.
    """
    for key in keys:
        value = content.get(key)

        if isinstance(value, (str, int, float, bool)):
            return str(value)

    return default


def yaml_to_searchable_text(
    content: Any,
    file_name: str,
) -> str:
    """
    Concept Card 전체 YAML을 검색 가능한 한글 텍스트로 변환합니다.
    """
    yaml_text = yaml.safe_dump(
        content,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )

    return (
        f"문서 유형: Concept Card\n"
        f"파일명: {file_name}\n\n"
        f"{yaml_text}"
    ).strip()


# ============================================================
# Concept Card 로드
# ============================================================

def load_concept_cards() -> tuple[list[Document], list[str]]:
    """
    knowledge-builder/concept_cards 아래의 YAML 파일을 읽어
    LangChain Document와 고정 ID 목록으로 변환합니다.
    """
    if not CONCEPT_CARD_DIR.exists():
        raise FileNotFoundError(
            f"Concept Card 폴더가 없습니다:\n"
            f"{CONCEPT_CARD_DIR}"
        )

    yaml_files = sorted(
        list(CONCEPT_CARD_DIR.glob("*.yaml"))
        + list(CONCEPT_CARD_DIR.glob("*.yml"))
    )

    if not yaml_files:
        raise FileNotFoundError(
            f"Concept Card YAML 파일이 없습니다:\n"
            f"{CONCEPT_CARD_DIR}"
        )

    documents: list[Document] = []
    document_ids: list[str] = []

    for file_path in yaml_files:
        try:
            with file_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                content = yaml.safe_load(file)

        except yaml.YAMLError as exc:
            print(
                f"[건너뜀] YAML 파싱 오류: "
                f"{file_path.name}"
            )
            print(f"  오류: {exc}")
            continue

        except OSError as exc:
            print(
                f"[건너뜀] 파일 읽기 오류: "
                f"{file_path.name}"
            )
            print(f"  오류: {exc}")
            continue

        if content is None:
            print(
                f"[건너뜀] 내용이 비어 있음: "
                f"{file_path.name}"
            )
            continue

        if not isinstance(content, dict):
            content = {
                "content": content,
            }

        card_type = "unknown"
        card_content = content
        card_types = content.get("concept_card_types")
        if isinstance(card_types, dict) and len(card_types) == 1:
            card_type, nested_content = next(iter(card_types.items()))
            if isinstance(nested_content, dict):
                card_content = nested_content

        page_content = yaml_to_searchable_text(
            content=content,
            file_name=file_path.name,
        )

        concept_id = get_scalar_value(
            content=card_content,
            keys=[
                "concept_id",
                "id",
                "seed_id",
            ],
            default=file_path.stem,
        )

        title = get_scalar_value(
            content=card_content,
            keys=[
                "title",
                "concept_name",
                "name",
                "topic",
            ],
            default=file_path.stem,
        )

        category = get_scalar_value(
            content=card_content,
            keys=[
                "category",
                "domain",
                "taxonomy",
            ],
            default="cooling_tower",
        )

        revision = get_scalar_value(
            content=card_content,
            keys=[
                "revision",
                "version",
            ],
            default="정보 없음",
        )

        metadata = {
            "source_type": "concept_card",
            "card_type": card_type,
            "source": file_path.name,
            "file_name": file_path.name,
            "document_title": title,
            "concept_id": concept_id,
            "category": category,
            "revision": revision,
            "language": "ko",
            "status": "active",
            "source_path": str(file_path.resolve()),
        }

        document_id = create_document_id(
            file_path=file_path,
        )

        metadata["document_id"] = document_id

        document = Document(
            page_content=page_content,
            metadata=metadata,
        )

        documents.append(document)
        document_ids.append(document_id)

        print(
            f"[로드] {file_path.name} "
            f"→ {title}"
        )

    return documents, document_ids


# ============================================================
# Vector DB 적재
# ============================================================

def build_vector_db() -> int:
    print("=" * 70)
    print("Concept Card Vector DB 적재 시작")
    print("=" * 70)
    print(f"Concept Card 폴더 : {CONCEPT_CARD_DIR}")
    print(f"Vector DB 위치    : {VECTOR_DB_DIR}")
    print(f"Collection        : {COLLECTION_NAME}")
    print(f"Embedding Model   : {EMBEDDING_MODEL_NAME}")
    print()

    try:
        documents, document_ids = load_concept_cards()

    except FileNotFoundError as exc:
        print(f"[오류] {exc}")
        return 1

    if not documents:
        print("[오류] 적재할 Concept Card가 없습니다.")
        return 1

    print()
    print(f"로드된 Concept Card: {len(documents)}개")
    print("임베딩 모델을 불러오는 중입니다...")

    print("ChromaDB에 저장하는 중입니다...")

    vector_store = create_vector_store(create_directory=True)

    # 삭제되거나 변경된 카드의 이전 Chunk가 남지 않도록 전체 교체합니다.
    vector_store._collection.delete(where={"source_type": "concept_card"})
    vector_store.add_documents(
        documents=documents,
        ids=document_ids,
    )

    print()
    print("=" * 70)
    print("Concept Card 적재 완료")
    print("=" * 70)
    print(f"Documents : {len(documents)}")
    print(f"Location  : {VECTOR_DB_DIR}")
    print(f"Collection: {COLLECTION_NAME}")

    return 0


if __name__ == "__main__":
    sys.exit(build_vector_db())

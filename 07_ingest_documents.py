from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from project_config import (
    COLLECTION_NAME,
    DOCUMENT_DIR,
    EMBEDDING_MODEL_NAME,
    VECTOR_DB_DIR,
    create_vector_store,
)


# ============================================================
# 기본 설정
# ============================================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# 한 페이지에서 추출된 글자 수가 이 값보다 작으면
# 스캔 PDF 또는 텍스트 추출 실패 가능성이 있다고 판단합니다.
MIN_PAGE_TEXT_LENGTH = 20

# 한 번에 Chroma에 저장할 Chunk 개수
BATCH_SIZE = 100


# ============================================================
# 텍스트 정리
# ============================================================

def normalize_korean_text(text: str) -> str:
    """
    PDF에서 추출된 한글 텍스트를 기본 정리합니다.

    - null 문자 제거
    - 불필요한 공백 정리
    - 과도한 빈 줄 제거
    - 줄 끝 하이픈 결합
    """
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # PDF 줄바꿈 때문에 단어가 하이픈으로 끊어진 경우
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # 탭과 여러 공백 정리
    text = re.sub(r"[ \t]+", " ", text)

    # 줄 앞뒤 공백 제거
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    # 빈 줄이 지나치게 반복되는 경우
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 문서 유형 추론
# ============================================================

def infer_source_type(file_name: str) -> str:
    """
    파일명을 기반으로 문서 유형을 간단히 추정합니다.
    PoC 단계용이며, 추후 metadata YAML로 교체할 수 있습니다.
    """
    lower_name = file_name.lower()

    procedure_keywords = [
        "절차",
        "procedure",
        "기동",
        "정지",
        "비정상",
        "비상",
        "점검절차",
        "운전절차",
    ]

    manual_keywords = [
        "매뉴얼",
        "manual",
        "운전지침",
        "운영지침",
        "설명서",
    ]

    if any(keyword in lower_name for keyword in procedure_keywords):
        return "plant_procedure"

    if any(keyword in lower_name for keyword in manual_keywords):
        return "plant_manual"

    return "plant_document"


# ============================================================
# Chunk ID 생성
# ============================================================

def create_chunk_id(
    pdf_path: Path,
    page_number: int,
    chunk_index: int,
) -> str:
    """
    동일 문서를 다시 적재해도 같은 ID가 생성되도록 합니다.
    Chroma upsert를 사용할 때 중복 적재를 방지합니다.
    """
    raw_value = (
        f"{pdf_path.resolve()}"
        f"|page={page_number}"
        f"|chunk={chunk_index}"
    )

    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()


# ============================================================
# PDF 로드
# ============================================================

def load_pdf_pages(pdf_path: Path) -> tuple[list[Document], list[int]]:
    """
    PDF를 페이지 단위로 읽습니다.

    반환값:
    - 정상적으로 텍스트를 추출한 페이지 목록
    - 텍스트가 거의 없었던 페이지 번호 목록
    """
    loader = PyPDFLoader(str(pdf_path))
    raw_pages = loader.load()

    valid_pages: list[Document] = []
    suspicious_pages: list[int] = []

    source_type = infer_source_type(pdf_path.name)

    for page_index, page in enumerate(raw_pages):
        page_number = page_index + 1
        cleaned_text = normalize_korean_text(page.page_content)

        if len(cleaned_text) < MIN_PAGE_TEXT_LENGTH:
            suspicious_pages.append(page_number)
            continue

        page.page_content = cleaned_text

        page.metadata.update(
            {
                "source_type": source_type,
                "file_name": pdf_path.name,
                "document_title": pdf_path.stem,
                "source_path": str(pdf_path.resolve()),
                "page": page_number,
                "language": "ko",
                "status": "active",
            }
        )

        valid_pages.append(page)

    return valid_pages, suspicious_pages


# ============================================================
# Chunk 분할
# ============================================================

def create_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    한글 문장과 절차 문서의 줄 구조를 고려한 기본 분할기입니다.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            "다.",
            "한다.",
            "하십시오.",
            "한다",
            "1.",
            "2.",
            "3.",
            "4.",
            "5.",
            ". ",
            " ",
            "",
        ],
    )


def split_pdf_into_chunks(
    pdf_path: Path,
    pages: list[Document],
    splitter: RecursiveCharacterTextSplitter,
) -> tuple[list[Document], list[str]]:
    """
    페이지별 텍스트를 Chunk로 분할하고 고정 ID를 생성합니다.
    """
    chunks: list[Document] = []
    chunk_ids: list[str] = []

    for page in pages:
        page_number = int(page.metadata.get("page", 0))

        page_chunks = splitter.split_documents([page])

        for chunk_index, chunk in enumerate(page_chunks):
            content = normalize_korean_text(chunk.page_content)

            if len(content) < MIN_PAGE_TEXT_LENGTH:
                continue

            chunk.page_content = content
            chunk.metadata.update(
                {
                    "chunk_index": chunk_index,
                    "chunk_size": len(content),
                }
            )

            chunk_id = create_chunk_id(
                pdf_path=pdf_path,
                page_number=page_number,
                chunk_index=chunk_index,
            )

            chunk.metadata["chunk_id"] = chunk_id

            chunks.append(chunk)
            chunk_ids.append(chunk_id)

    return chunks, chunk_ids


# ============================================================
# Chroma 저장
# ============================================================

def batched(
    documents: list[Document],
    ids: list[str],
    batch_size: int,
) -> Iterable[tuple[list[Document], list[str]]]:
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        yield documents[start:end], ids[start:end]


def save_chunks(
    vector_store: Chroma,
    documents: list[Document],
    ids: list[str],
) -> None:
    """
    동일 ID가 이미 있으면 갱신되도록 upsert를 사용합니다.
    Chroma는 ID와 메타데이터를 함께 저장할 수 있습니다. 음
    """
    if not documents:
        return

    collection = vector_store._collection

    for batch_number, (document_batch, id_batch) in enumerate(
        batched(documents, ids, BATCH_SIZE),
        start=1,
    ):
        texts = [document.page_content for document in document_batch]
        metadatas = [document.metadata for document in document_batch]

        embeddings = vector_store._embedding_function.embed_documents(texts)

        collection.upsert(
            ids=id_batch,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        print(
            f"  저장 배치 {batch_number}: "
            f"{len(document_batch)}개 Chunk"
        )


# ============================================================
# 메인 처리
# ============================================================

def find_pdf_files() -> list[Path]:
    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError(
            f"문서 폴더가 없습니다: {DOCUMENT_DIR}\n"
            "프로젝트 루트에 'documents' 폴더를 만들어 주세요."
        )

    return sorted(
        path
        for path in DOCUMENT_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def main() -> int:
    print("=" * 70)
    print("발전소 PDF 문서 RAG 적재 시작")
    print("=" * 70)
    print(f"문서 폴더: {DOCUMENT_DIR}")
    print(f"Vector DB: {VECTOR_DB_DIR}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Embedding: {EMBEDDING_MODEL_NAME}")
    print()

    try:
        pdf_files = find_pdf_files()
    except FileNotFoundError as exc:
        print(f"[오류] {exc}")
        return 1

    if not pdf_files:
        print("[오류] PDF 파일을 찾지 못했습니다.")
        return 1

    print(f"발견한 PDF: {len(pdf_files)}개")
    for pdf_path in pdf_files:
        print(f"  - {pdf_path.name}")
    print()

    splitter = create_text_splitter()
    vector_store = create_vector_store(create_directory=True)
    for source_type in (
        "plant_procedure",
        "plant_manual",
        "plant_document",
        "vendor_manual",
    ):
        vector_store._collection.delete(where={"source_type": source_type})

    total_pages = 0
    total_chunks = 0
    failed_files: list[str] = []
    ocr_suspected: dict[str, list[int]] = {}

    for file_index, pdf_path in enumerate(pdf_files, start=1):
        print("-" * 70)
        print(f"[{file_index}/{len(pdf_files)}] {pdf_path.name}")

        try:
            pages, suspicious_pages = load_pdf_pages(pdf_path)

            if suspicious_pages:
                ocr_suspected[pdf_path.name] = suspicious_pages

            if not pages:
                print(
                    "  [건너뜀] 추출 가능한 텍스트가 없습니다. "
                    "스캔 PDF일 가능성이 있습니다."
                )
                continue

            chunks, chunk_ids = split_pdf_into_chunks(
                pdf_path=pdf_path,
                pages=pages,
                splitter=splitter,
            )

            print(f"  텍스트 추출 페이지: {len(pages)}")
            print(f"  생성 Chunk: {len(chunks)}")
            print(f"  문서 유형: {infer_source_type(pdf_path.name)}")

            save_chunks(
                vector_store=vector_store,
                documents=chunks,
                ids=chunk_ids,
            )

            total_pages += len(pages)
            total_chunks += len(chunks)

            print("  [완료]")

        except Exception as exc:
            failed_files.append(pdf_path.name)
            print(f"  [실패] {type(exc).__name__}: {exc}")

    print()
    print("=" * 70)
    print("적재 결과")
    print("=" * 70)
    print(f"전체 PDF: {len(pdf_files)}개")
    print(f"처리 페이지: {total_pages}개")
    print(f"저장 Chunk: {total_chunks}개")
    print(f"실패 파일: {len(failed_files)}개")

    if failed_files:
        print("\n실패한 파일:")
        for file_name in failed_files:
            print(f"  - {file_name}")

    if ocr_suspected:
        print("\n텍스트가 거의 없었던 페이지:")
        print("스캔 이미지이거나 텍스트 추출이 실패한 페이지일 수 있습니다.")

        for file_name, page_numbers in ocr_suspected.items():
            preview = ", ".join(map(str, page_numbers[:20]))

            if len(page_numbers) > 20:
                preview += ", ..."

            print(f"  - {file_name}: {preview}")

    print()
    print("PDF 문서 적재가 종료되었습니다.")

    return 0 if not failed_files else 2


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from category_manager import (
    add_custom_category,
    delete_category,
    load_all_categories,
    load_category_rules,
)
from knowledge_tree import build_tree_dot, load_knowledge_tree
from pipeline_utils import (
    DETAIL_SECTIONS,
    load_category_card_types,
    parse_yaml_response,
    validate_seed_repository,
)
from project_config import (
    COLLECTION_NAME,
    CONCEPT_CARD_DIR,
    DOCUMENT_DIR,
    EMBEDDING_MODEL_NAME,
    ENV_PATH,
    OLLAMA_MODEL_NAME,
    PROJECT_DIR,
    QUESTIONS_DIR,
    RAW_KNOWLEDGE_DIR,
    RAW_RESPONSE_DIR,
    SEEDS_DIR,
    STUDENT_DEFAULT_MODEL,
    TEACHER_DEFAULT_MODELS,
    VECTOR_DB_DIR,
)


st.set_page_config(
    page_title="Cooling Tower RAG 관리",
    page_icon="🛠️",
    layout="wide",
)


def vector_summary() -> tuple[int, Counter]:
    if not VECTOR_DB_DIR.exists():
        return 0, Counter()

    import chromadb

    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return 0, Counter()

    result = collection.get(include=["metadatas"])
    metadata = result.get("metadatas") or []
    return len(result.get("ids") or []), Counter(
        item.get("source_type", "unknown") for item in metadata
    )


def vectorized_concept_ids() -> set[str]:
    if not VECTOR_DB_DIR.exists():
        return set()

    import chromadb

    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return set()

    result = collection.get(
        where={"source_type": "concept_card"},
        include=["metadatas"],
    )
    return {
        str(item["concept_id"])
        for item in (result.get("metadatas") or [])
        if item.get("concept_id")
    }


@st.cache_data(ttl=10)
def installed_ollama_models() -> list[str]:
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    lines = result.stdout.splitlines()[1:]
    return [line.split()[0] for line in lines if line.strip()]


def run_command(command: list[str], label: str) -> bool:
    lines: list[str] = []
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if command[1].startswith(("07_", "08_")):
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")

    with st.status(label, expanded=True) as status:
        log_area = st.empty()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            log_area.code("\n".join(lines[-40:]), language="text")

        return_code = process.wait()
        if return_code == 0:
            status.update(label=f"{label} — 완료", state="complete")
            return True

        status.update(label=f"{label} — 실패", state="error")
        return False


def script_command(script: str, *args: str) -> list[str]:
    return [sys.executable, script, *args]


def available_seed_ids(category: str) -> list[str]:
    path = SEEDS_DIR / f"{category}.yaml"
    if not path.exists():
        return []
    try:
        data = parse_yaml_response(path.read_text(encoding="utf-8"))
        return [
            str(item["concept_id"])
            for item in validate_seed_repository(data, category)
        ]
    except Exception:
        return []


def render_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def render_file_preview(path: Path, empty_message: str) -> None:
    if not path.exists():
        st.info(empty_message)
        return

    content = path.read_text(encoding="utf-8")
    st.caption(f"{path.relative_to(PROJECT_DIR)} · {len(content):,}자")
    st.code(
        content,
        language="yaml" if path.suffix in {".yaml", ".yml"} else "markdown",
        line_numbers=True,
    )


def overview_page() -> None:
    render_header(
        "파이프라인 개요",
        "Teacher 지식 수집부터 Vector DB와 RAG까지 현재 상태를 확인합니다.",
    )
    env = dotenv_values(ENV_PATH)
    vector_count, source_types = vector_summary()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Seed", len(list(SEEDS_DIR.glob("*.yaml"))))
    col2.metric("Concept Card", len(list(CONCEPT_CARD_DIR.glob("*.yaml"))))
    col3.metric("PDF", len(list(DOCUMENT_DIR.glob("*.pdf"))))
    col4.metric("Vector 문서", vector_count)

    st.subheader("연결 상태")
    providers = {
        "OpenAI": "OPENAI_API_KEY",
        "Anthropic": "ANTHROPIC_API_KEY",
        "Gemini": "GEMINI_API_KEY",
    }
    columns = st.columns(3)
    for column, (label, key) in zip(columns, providers.items()):
        if env.get(key):
            column.success(f"{label}: API Key 설정됨")
        else:
            column.error(f"{label}: API Key 없음")

    st.subheader("현재 모델")
    st.code(
        (
            f"Student 기본값: {STUDENT_DEFAULT_MODEL}\n"
            f"RAG Ollama: {OLLAMA_MODEL_NAME}\n"
            f"Embedding: {EMBEDDING_MODEL_NAME}"
        ),
        language="text",
    )

    st.subheader("Vector DB 구성")
    if source_types:
        st.bar_chart(dict(source_types), horizontal=True)
    else:
        st.info("아직 적재된 Vector 데이터가 없습니다.")


def pipeline_page() -> None:
    render_header(
        "지식 수집 파이프라인",
        "API 공급자와 모델을 선택하고 1차 Seed부터 Concept Card까지 실행합니다.",
    )
    category_mappings = load_category_card_types()
    category_rules = load_category_rules()
    categories = load_all_categories()
    left, right = st.columns([1, 2])
    with left:
        category = st.selectbox(
            "Category",
            [str(item["id"]) for item in categories],
            format_func=lambda value: next(
                f"{value} — {item.get('name', value)}"
                for item in categories
                if item["id"] == value
            ),
            help="Category는 1차 Seed를 수집할 지식 범위입니다.",
        )
        provider = st.selectbox(
            "Teacher API",
            list(TEACHER_DEFAULT_MODELS),
            format_func=lambda value: {
                "gpt": "OpenAI",
                "claude": "Anthropic",
                "gemini": "Google Gemini",
            }[value],
        )
        default_model = TEACHER_DEFAULT_MODELS[provider]
        model_choice = st.selectbox(
            "Teacher 모델",
            [default_model, "직접 입력"],
            help=(
                "1차 Seed와 2차 상세 지식을 답변할 외부 API 모델입니다. "
                "RAG 답변용 Ollama 및 임베딩 모델과는 별개입니다."
            ),
        )
        model = (
            st.text_input(
                "직접 입력할 모델 ID",
                placeholder="공급자의 모델 ID를 입력하세요.",
            )
            if model_choice == "직접 입력"
            else model_choice
        )
        st.caption(
            f"Teacher: {provider} / {model or '모델 ID 미입력'} · "
            f"RAG: Ollama {OLLAMA_MODEL_NAME}"
        )
        installed_models = installed_ollama_models()
        if installed_models:
            default_index = (
                installed_models.index(STUDENT_DEFAULT_MODEL)
                if STUDENT_DEFAULT_MODEL in installed_models
                else 0
            )
            student_model = st.selectbox(
                "Student 모델 (로컬 Ollama)",
                installed_models,
                index=default_index,
                help="1차 및 2차 Teacher 질문지를 작성하고 개선하는 로컬 모델입니다.",
            )
        else:
            student_model = st.text_input(
                "Student 모델 (로컬 Ollama)",
                value=STUDENT_DEFAULT_MODEL,
                help="설치 모델을 조회할 수 없어 모델 ID를 직접 입력합니다.",
            )

        with st.expander("Student 모델 다운로드"):
            download_model = st.text_input(
                "다운로드할 Ollama 모델",
                value=STUDENT_DEFAULT_MODEL,
                key="download_student_model",
            )
            if st.button(
                "ollama pull 실행",
                disabled=not download_model.strip(),
                use_container_width=True,
            ):
                if run_command(
                    ["ollama", "pull", download_model.strip()],
                    f"{download_model.strip()} 다운로드",
                ):
                    installed_ollama_models.clear()
                    st.success("다운로드가 완료됐습니다. 페이지를 새로고침하세요.")

        seeds = available_seed_ids(category)
        concept_id = st.selectbox(
            "상세화할 Seed",
            seeds,
            disabled=not seeds,
            placeholder="먼저 Seed를 생성하세요.",
        )
        allowed_card_types = category_rules.get(category, [])
        default_card_type = category_mappings.get(category)
        card_type_options = allowed_card_types or list(DETAIL_SECTIONS)
        default_card_index = (
            card_type_options.index(default_card_type)
            if default_card_type in card_type_options
            else 0
        )
        card_type = st.selectbox(
            "선택한 Seed의 Card Template",
            card_type_options,
            index=default_card_index,
            disabled=not concept_id or len(card_type_options) == 1,
            help=(
                "2차 질문과 최종 Card의 필드 구조입니다. 기본 Category는 "
                "호환 Template이 고정됩니다."
            ),
        )

    with right:
        st.markdown(
            """
1. 1차 질문지를 생성하고 Teacher에게 주요 주제를 요청합니다.
2. 응답을 검증해 Seed Repository를 만듭니다.
3. 선택한 Seed로 2차 상세 질문을 생성합니다.
4. 상세 응답을 검증해 Concept Card로 저장합니다.
"""
        )

    first_question_path = QUESTIONS_DIR / f"{category}_seed_teacher_prompt.md"
    first_response_path = RAW_RESPONSE_DIR / category / f"{provider}.yaml"
    seed_path = SEEDS_DIR / f"{category}.yaml"
    detail_question_dir = (
        QUESTIONS_DIR / "details" / category / concept_id
        if concept_id
        else None
    )
    detail_response_dir = (
        RAW_KNOWLEDGE_DIR / category / concept_id / provider
        if concept_id
        else None
    )
    detail_question_count = (
        len(list(detail_question_dir.glob("*.md")))
        if detail_question_dir and detail_question_dir.exists()
        else 0
    )
    detail_response_count = (
        len(list(detail_response_dir.glob("*.yaml")))
        if detail_response_dir and detail_response_dir.exists()
        else 0
    )
    card_path = CONCEPT_CARD_DIR / f"{concept_id}.yaml" if concept_id else None

    status_columns = st.columns(6)
    statuses = [
        ("1차 질문", first_question_path.exists()),
        ("1차 응답", first_response_path.exists()),
        ("Seed", seed_path.exists()),
        ("2차 질문 4개", detail_question_count == 4),
        ("2차 응답 4개", detail_response_count == 4),
        ("Card", bool(card_path and card_path.exists())),
    ]
    for column, (label, complete) in zip(status_columns, statuses):
        if complete:
            column.success(f"✓ {label}")
        else:
            column.info(f"○ {label}")

    common_model = ["--teacher", provider, "--model", model]
    model_missing = not model.strip()
    student_model_missing = not student_model.strip()
    student_args = ["--student-model", student_model]
    button_columns = st.columns(3)
    if button_columns[0].button(
        "① 1차 질문 생성",
        use_container_width=True,
        disabled=student_model_missing,
    ):
        run_command(
            script_command(
                "01_student_agent.py",
                category,
                *student_args,
            ),
            "Student 1차 질문 생성",
        )

    if button_columns[1].button(
        "② 1차 API 호출",
        use_container_width=True,
        disabled=model_missing or not first_question_path.exists(),
    ):
        run_command(
            script_command(
                "02_teacher_connector.py",
                category,
                *common_model,
            ),
            "Teacher 1차 응답 수집",
        )

    if button_columns[2].button(
        "③ Seed 검증",
        use_container_width=True,
        disabled=not first_response_path.exists(),
    ):
        run_command(
            script_command(
                "03_build_seed_repository.py",
                category,
                "--teacher",
                provider,
            ),
            "Seed Repository 생성",
        )

    detail_columns = st.columns(3)
    detail_disabled = not concept_id
    if detail_columns[0].button(
        "④ 2차 질문 생성",
        use_container_width=True,
        disabled=detail_disabled or student_model_missing or not seed_path.exists(),
    ):
        run_command(
            script_command(
                "04_generate_detail_prompt.py",
                concept_id,
                "--category",
                category,
                *student_args,
                "--card-type",
                card_type,
            ),
            "Student 2차 상세 질문 생성",
        )

    if detail_columns[1].button(
        "⑤ 2차 API 호출",
        use_container_width=True,
        disabled=(
            detail_disabled
            or model_missing
            or detail_question_count != 4
        ),
    ):
        run_command(
            script_command(
                "05_collect_detail_knowledge.py",
                concept_id,
                "--category",
                category,
                *common_model,
            ),
            "Teacher 2차 응답 수집",
        )

    if detail_columns[2].button(
        "⑥ Card 검증",
        use_container_width=True,
        disabled=detail_disabled or detail_response_count != 4,
    ):
        run_command(
            script_command(
                "06_build_concept_card.py",
                concept_id,
                "--category",
                category,
                "--teacher",
                provider,
                "--card-type",
                card_type,
            ),
            "Concept Card 생성",
        )

    st.divider()
    st.subheader("단계별 결과 미리보기")
    selected_concept = concept_id or ""
    preview_tabs = st.tabs(
        ["1차 질문", "1차 응답", "Seed", "2차 질문", "2차 응답", "Concept Card"]
    )
    with preview_tabs[0]:
        render_file_preview(
            QUESTIONS_DIR / f"{category}_seed_teacher_prompt.md",
            "아직 1차 질문지가 없습니다.",
        )
    with preview_tabs[1]:
        render_file_preview(
            RAW_RESPONSE_DIR / category / f"{provider}.yaml",
            "아직 선택한 Teacher의 1차 응답이 없습니다.",
        )
    with preview_tabs[2]:
        render_file_preview(
            SEEDS_DIR / f"{category}.yaml",
            "아직 검증된 Seed Repository가 없습니다.",
        )
    with preview_tabs[3]:
        if selected_concept:
            question_files = sorted(
                (
                    QUESTIONS_DIR / "details" / category / selected_concept
                ).glob("*.md")
            )
            if question_files:
                question_file = st.selectbox(
                    "질문 섹션",
                    question_files,
                    format_func=lambda path: path.stem,
                    key="pipeline_question_section",
                )
                render_file_preview(question_file, "2차 질문지가 없습니다.")
            else:
                st.info("아직 선택한 Seed의 2차 질문지가 없습니다.")
        else:
            st.info("Seed를 선택하면 2차 질문지를 표시합니다.")
    with preview_tabs[4]:
        if selected_concept:
            response_files = sorted(
                (
                    RAW_KNOWLEDGE_DIR
                    / category
                    / selected_concept
                    / provider
                ).glob("*.yaml")
            )
            if response_files:
                response_file = st.selectbox(
                    "응답 섹션",
                    response_files,
                    format_func=lambda path: path.stem,
                    key="pipeline_response_section",
                )
                render_file_preview(response_file, "2차 응답이 없습니다.")
            else:
                st.info("아직 선택한 Teacher의 섹션별 2차 응답이 없습니다.")
        else:
            st.info("Seed를 선택하면 2차 응답을 표시합니다.")
    with preview_tabs[5]:
        if selected_concept:
            render_file_preview(
                CONCEPT_CARD_DIR / f"{selected_concept}.yaml",
                "아직 검증된 Concept Card가 없습니다.",
            )
        else:
            st.info("Seed를 선택하면 Concept Card를 표시합니다.")


def vector_page() -> None:
    render_header(
        "Vector DB",
        "PDF와 Concept Card를 적재하고 소스 유형별 문서 수를 확인합니다.",
    )
    count, source_types = vector_summary()
    col1, col2 = st.columns(2)
    col1.metric("전체 Vector 문서", count)
    col2.metric("Collection", COLLECTION_NAME)
    if source_types:
        st.dataframe(
            [
                {"source_type": key, "count": value}
                for key, value in sorted(source_types.items())
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("PDF 업로드")
    uploaded_files = st.file_uploader(
        "PDF 파일을 선택하세요.",
        type=["pdf"],
        accept_multiple_files=True,
        help="선택한 파일은 프로젝트의 documents 폴더에 저장됩니다.",
    )
    replace_existing = st.checkbox(
        "같은 이름의 기존 PDF 덮어쓰기",
        value=False,
    )
    if st.button(
        "업로드한 PDF 저장",
        disabled=not uploaded_files,
        use_container_width=True,
    ):
        saved: list[str] = []
        skipped: list[str] = []
        invalid: list[str] = []
        DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

        for uploaded in uploaded_files:
            safe_name = Path(uploaded.name).name
            content = uploaded.getvalue()
            if not safe_name.lower().endswith(".pdf") or not content.startswith(b"%PDF"):
                invalid.append(safe_name)
                continue

            destination = DOCUMENT_DIR / safe_name
            if destination.exists() and not replace_existing:
                skipped.append(safe_name)
                continue

            destination.write_bytes(content)
            saved.append(safe_name)

        if saved:
            st.success(f"{len(saved)}개 PDF를 저장했습니다: {', '.join(saved)}")
        if skipped:
            st.warning(
                "같은 이름의 파일이 있어 건너뛰었습니다: "
                + ", ".join(skipped)
            )
        if invalid:
            st.error("유효한 PDF가 아니어서 제외했습니다: " + ", ".join(invalid))

    existing_pdfs = sorted(DOCUMENT_DIR.glob("*.pdf"))
    with st.expander(f"현재 PDF {len(existing_pdfs)}개"):
        for pdf_path in existing_pdfs:
            st.write(f"• {pdf_path.name} ({pdf_path.stat().st_size / 1024 / 1024:.1f} MB)")

    st.subheader("Vector 적재")
    buttons = st.columns(2)
    if buttons[0].button("⑦ PDF 재적재", use_container_width=True):
        if run_command(
            script_command("07_ingest_documents.py"),
            "PDF Vector DB 적재",
        ):
            st.rerun()
    if buttons[1].button("⑧ Concept Card 재적재", use_container_width=True):
        if run_command(
            script_command("08_ingest.py"),
            "Concept Card Vector DB 적재",
        ):
            st.rerun()


def artifacts_page() -> None:
    render_header(
        "응답과 산출물",
        "각 단계에서 생성된 질문, 원본 응답, Seed와 Card를 비교합니다.",
    )
    groups = {
        "질문지": QUESTIONS_DIR,
        "1차 응답": RAW_RESPONSE_DIR,
        "2차 응답": RAW_KNOWLEDGE_DIR,
        "Seed": SEEDS_DIR,
        "Concept Card": CONCEPT_CARD_DIR,
    }
    group_name = st.selectbox("단계", list(groups))
    base = groups[group_name]
    files = sorted(
        path for path in base.rglob("*") if path.is_file() and path.suffix != ".DS_Store"
    )
    if not files:
        st.info("표시할 파일이 없습니다.")
        return

    selected = st.selectbox(
        "파일",
        files,
        format_func=lambda path: str(path.relative_to(PROJECT_DIR)),
    )
    content = selected.read_text(encoding="utf-8")
    st.caption(f"{len(content):,}자 · {selected}")
    st.code(
        content,
        language="yaml" if selected.suffix in {".yaml", ".yml"} else "markdown",
        line_numbers=True,
    )


def category_page() -> None:
    render_header(
        "Category 관리",
        "1차 Seed 수집 범위인 Category를 추가하거나 연관 데이터를 포함해 삭제합니다.",
    )
    categories = load_all_categories()
    category_lookup = {str(item["id"]): item for item in categories}

    st.subheader("현재 Category")
    st.dataframe(
        [
            {
                "category_id": category_id,
                "name": item.get("name", category_id),
                "purpose": item.get("purpose", ""),
                "seed_count": len(available_seed_ids(category_id)),
            }
            for category_id, item in category_lookup.items()
        ],
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)
    with left:
        st.subheader("새 Category 추가")
        with st.form("new_category_form"):
            new_id = st.text_input(
                "Category ID",
                placeholder="water_chemistry",
                help="소문자 snake_case 형식을 사용합니다.",
            )
            new_name = st.text_input(
                "표시 이름",
                placeholder="Water Chemistry",
            )
            new_purpose = st.text_area(
                "지식 수집 목적",
                placeholder="냉각수 화학 관리와 관련된 지식을 수집합니다.",
            )
            submitted = st.form_submit_button(
                "Category 추가",
                use_container_width=True,
            )
        if submitted:
            try:
                add_custom_category(
                    new_id,
                    new_name,
                    new_purpose,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(f"{new_id} Category를 추가했습니다.")
                st.rerun()

    with right:
        st.subheader("Category 삭제")
        delete_id = st.selectbox(
            "삭제할 Category",
            list(category_lookup),
            format_func=lambda value: (
                f"{value} — {category_lookup[value].get('name', value)}"
            ),
        )
        st.error(
            "삭제하면 해당 Category의 1·2차 질문, Teacher 응답, Seed, "
            "Concept Card와 Vector 데이터가 함께 삭제됩니다."
        )
        confirmation = st.text_input(
            f"확인을 위해 '{delete_id}'를 입력하세요.",
            key="delete_category_confirmation",
        )
        if st.button(
            "Category와 전체 연관 데이터 삭제",
            type="primary",
            use_container_width=True,
            disabled=confirmation != delete_id,
        ):
            try:
                counts = delete_category(delete_id)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"{delete_id} 삭제 완료 — 파일 {counts['files']}개, "
                    f"Card {counts['cards']}개, Vector {counts['vectors']}개 제거"
                )
                st.rerun()

    st.info(
        "Category는 1차 지식 수집 범위입니다. Card Template은 Category 관리가 "
        "아니라 Seed를 선택해 2차 질문을 시작할 때 결정됩니다."
    )


def knowledge_tree_page() -> None:
    render_header(
        "지식 트리",
        "Category에서 Seed, 상세 응답, Concept Card와 Vector DB까지 연결 상태를 봅니다.",
    )
    categories = load_knowledge_tree(vectorized_concept_ids())
    populated = [item.category_id for item in categories if item.seeds]

    selected_categories = st.multiselect(
        "표시할 Category",
        [item.category_id for item in categories],
        default=populated,
        help="데이터가 많으면 한두 Category만 선택하면 트리를 읽기 쉽습니다.",
    )
    show_empty = st.checkbox("Seed가 없는 Category도 표시", value=False)
    filtered = [
        item
        for item in categories
        if item.category_id in selected_categories
        and (show_empty or item.seeds)
    ]

    all_seeds = [seed for category in filtered for seed in category.seeds]
    metric_columns = st.columns(5)
    metric_columns[0].metric("Category", len(filtered))
    metric_columns[1].metric("Seed", len(all_seeds))
    metric_columns[2].metric(
        "2차 응답",
        sum(bool(seed.detail_responses) for seed in all_seeds),
    )
    metric_columns[3].metric(
        "Concept Card",
        sum(seed.concept_card.exists() for seed in all_seeds),
    )
    metric_columns[4].metric(
        "Vector 완료",
        sum(seed.vectorized for seed in all_seeds),
    )

    st.caption(
        "색상: 노랑 Seed · 주황 질문 · 보라 Teacher 응답 · "
        "연두 Concept Card · 진한 초록 Vector 적재"
    )
    if filtered:
        st.graphviz_chart(build_tree_dot(filtered), width="stretch")
    else:
        st.info("표시할 Category를 선택하세요.")

    st.subheader("Seed 상세")
    seed_lookup = {
        f"{seed.category} / {seed.concept_id}": seed
        for category in filtered
        for seed in category.seeds
    }
    if not seed_lookup:
        st.info("선택한 Category에 Seed가 없습니다.")
        return

    selected_key = st.selectbox("Seed 선택", list(seed_lookup))
    selected = seed_lookup[selected_key]
    left, right = st.columns([1, 2])
    with left:
        st.write(f"**이름:** {selected.name}")
        st.write(f"**우선순위:** {selected.priority}")
        st.write(f"**현재 단계:** {selected.stage}")
        st.write(f"**설명:** {selected.description}")
    with right:
        detail_tabs = st.tabs(["2차 질문", "2차 응답", "Concept Card"])
        with detail_tabs[0]:
            if selected.detail_questions:
                question = st.selectbox(
                    "질문 섹션",
                    selected.detail_questions,
                    format_func=lambda path: path.stem,
                    key=f"tree_question_{selected.concept_id}",
                )
                render_file_preview(question, "아직 2차 질문이 없습니다.")
            else:
                st.info("아직 2차 질문이 없습니다.")
        with detail_tabs[1]:
            if selected.detail_responses:
                response = st.selectbox(
                    "Teacher 응답",
                    selected.detail_responses,
                    format_func=lambda path: f"{path.parent.name} / {path.stem}",
                    key=f"tree_response_{selected.concept_id}",
                )
                render_file_preview(response, "아직 2차 응답이 없습니다.")
            else:
                st.info("아직 2차 응답이 없습니다.")
        with detail_tabs[2]:
            render_file_preview(
                selected.concept_card,
                "아직 Concept Card가 없습니다.",
            )


def rag_test_page() -> None:
    render_header(
        "RAG 테스트",
        "현재 Vector DB와 Ollama 모델로 답변 생성 과정을 확인합니다.",
    )
    question = st.text_area(
        "질문",
        value="냉각탑 접근온도가 높아지는 주요 원인은 무엇인가?",
    )
    top_k = st.slider("검색 문서 수", 3, 15, 5)
    if st.button("검색하고 답변 생성", type="primary", disabled=not question.strip()):
        from rag_service import RAGService

        with st.status("RAG 처리 중", expanded=True) as status:
            st.write("임베딩 모델과 Vector DB를 불러옵니다.")
            service = RAGService()
            st.write("관련 문서를 검색하고 Ollama에 Context를 전달합니다.")
            result = service.answer(question, top_k=top_k)
            status.update(label="RAG 답변 생성 완료", state="complete")

        st.subheader("답변")
        st.markdown(result.answer)
        st.subheader(f"검색 근거 {len(result.sources)}건")
        for source in result.sources:
            with st.expander(
                f"{source.rank}. {source.file_name} · 페이지 {source.page}"
            ):
                st.json(source.metadata)
                st.text(source.content)


navigation = st.navigation(
    [
        st.Page(overview_page, title="개요", icon="📊", default=True),
        st.Page(pipeline_page, title="지식 파이프라인", icon="🔄"),
        st.Page(category_page, title="Category 관리", icon="🗂️"),
        st.Page(vector_page, title="Vector DB", icon="🧱"),
        st.Page(knowledge_tree_page, title="지식 트리", icon="🌳"),
        st.Page(artifacts_page, title="응답·산출물", icon="📄"),
        st.Page(rag_test_page, title="RAG 테스트", icon="💬"),
    ]
)
_navigation_result = navigation.run()

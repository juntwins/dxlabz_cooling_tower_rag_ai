from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


SEED_REQUIRED_FIELDS = {
    "concept_id",
    "name",
    "category",
    "concept_type",
    "short_description",
    "why_important_for_operation",
    "related_equipment_systems",
    "expected_related_categories",
    "priority",
}

DETAIL_SECTIONS = {
    "failure_mode": [
        (
            "01_symptoms",
            [
                "name",
                "category",
                "definition",
                "observable_symptoms",
                "related_operating_parameters",
            ],
        ),
        (
            "02_causes",
            ["possible_causes", "failure_mechanism", "related_components"],
        ),
        ("03_diagnostics", ["diagnostic_methods"]),
        (
            "04_actions",
            ["maintenance_actions", "operational_consequences", "uncertainty_notes"],
        ),
    ],
    "component": [
        (
            "01_function",
            ["name", "category", "function", "normal_operating_condition"],
        ),
        (
            "02_failures",
            ["common_failures", "degradation_mechanisms", "related_failure_modes"],
        ),
        ("03_diagnostics", ["inspection_methods"]),
        ("04_actions", ["maintenance_actions", "uncertainty_notes"]),
    ],
    "performance_indicator": [
        (
            "01_definition",
            [
                "name",
                "category",
                "definition",
                "formula",
                "normal_interpretation",
                "related_operating_parameters",
            ],
        ),
        ("02_abnormal", ["abnormal_patterns", "related_failure_modes"]),
        ("03_diagnostics", ["diagnostic_use"]),
        ("04_limitations", ["uncertainty_notes"]),
    ],
}


def load_category_card_types() -> dict[str, str]:
    from project_config import TAXONOMY_DIR

    path = TAXONOMY_DIR / "category_mappings.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mappings = data.get("category_to_card_type", {})
    if not isinstance(mappings, dict):
        raise ValueError("category_to_card_type은 YAML mapping이어야 합니다.")
    return {str(category): str(card_type) for category, card_type in mappings.items()}


def parse_yaml_response(content: str) -> dict[str, Any]:
    """Parse a Teacher YAML response, including fenced Markdown YAML."""
    text = content.strip()
    fenced = re.fullmatch(r"```(?:yaml|yml)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("Teacher 응답의 최상위 구조는 YAML mapping이어야 합니다.")
    return data


def write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def validate_seed_repository(
    data: dict[str, Any],
    expected_category: str | None = None,
) -> list[dict[str, Any]]:
    concepts = data.get("seed_concepts")
    if not isinstance(concepts, list) or not concepts:
        raise ValueError("seed_concepts는 하나 이상의 항목을 가진 목록이어야 합니다.")

    seen_ids: set[str] = set()
    for index, concept in enumerate(concepts, start=1):
        if not isinstance(concept, dict):
            raise ValueError(f"Seed {index}가 YAML mapping이 아닙니다.")

        missing = SEED_REQUIRED_FIELDS - concept.keys()
        if missing:
            raise ValueError(
                f"Seed {index}에 필수 필드가 없습니다: {', '.join(sorted(missing))}"
            )

        concept_id = str(concept["concept_id"])
        if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", concept_id):
            raise ValueError(f"잘못된 concept_id 형식입니다: {concept_id}")
        if concept_id in seen_ids:
            raise ValueError(f"중복 concept_id입니다: {concept_id}")
        seen_ids.add(concept_id)

        if expected_category and concept["category"] != expected_category:
            raise ValueError(
                f"{concept_id}의 category가 {expected_category}가 아닙니다."
            )

    return concepts


def load_seed(
    path: Path,
    concept_id: str,
    expected_category: str | None = None,
) -> dict[str, Any]:
    data = parse_yaml_response(path.read_text(encoding="utf-8"))
    concepts = validate_seed_repository(data, expected_category)

    for concept in concepts:
        if concept["concept_id"] == concept_id:
            return concept

    available = ", ".join(str(item["concept_id"]) for item in concepts)
    raise ValueError(
        f"Seed에 concept_id '{concept_id}'가 없습니다. 사용 가능: {available}"
    )

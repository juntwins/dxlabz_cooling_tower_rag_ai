import argparse
from pathlib import Path
from typing import Any

import yaml

from pipeline_utils import (
    DETAIL_SECTIONS,
    load_category_card_types,
    parse_yaml_response,
    write_yaml,
)
from project_config import CONCEPT_CARD_DIR, RAW_KNOWLEDGE_DIR, TAXONOMY_DIR


def load_section_fields(
    path: Path,
    concept_id: str,
    expected_section: str,
    expected_fields: set[str],
) -> dict[str, Any]:
    data = parse_yaml_response(path.read_text(encoding="utf-8"))
    if data.get("concept_id") != concept_id:
        raise ValueError(
            f"{path.name}: concept_id가 일치하지 않습니다: "
            f"{data.get('concept_id')} != {concept_id}"
        )
    if data.get("section") != expected_section:
        raise ValueError(
            f"{path.name}: section이 일치하지 않습니다: "
            f"{data.get('section')} != {expected_section}"
        )

    fields = data.get("fields")
    if not isinstance(fields, dict):
        raise ValueError(f"{path.name}: fields는 YAML mapping이어야 합니다.")

    missing = expected_fields - fields.keys()
    extra = fields.keys() - expected_fields
    if missing:
        raise ValueError(
            f"{path.name}: 필수 필드가 없습니다: {', '.join(sorted(missing))}"
        )
    if extra:
        raise ValueError(
            f"{path.name}: 요청하지 않은 필드가 있습니다: {', '.join(sorted(extra))}"
        )
    return fields


def build_concept_card(
    category: str,
    concept_id: str,
    teacher_name: str,
    card_type: str | None = None,
) -> Path:
    card_type = card_type or load_category_card_types().get(category)
    if not card_type:
        raise ValueError(f"지원하지 않는 Concept Card category입니다: {category}")

    response_dir = RAW_KNOWLEDGE_DIR / category / concept_id / teacher_name
    if not response_dir.exists():
        raise FileNotFoundError(f"Detailed response folder not found: {response_dir}")

    merged: dict[str, Any] = {"concept_id": concept_id}
    for section, field_names in DETAIL_SECTIONS[card_type]:
        response_path = response_dir / f"{section}.yaml"
        if not response_path.exists():
            raise FileNotFoundError(f"Section response not found: {response_path}")

        fields = load_section_fields(
            response_path,
            concept_id,
            section,
            set(field_names),
        )
        overlap = merged.keys() & fields.keys()
        if overlap:
            raise ValueError(
                f"{response_path.name}: 중복 필드가 있습니다: "
                f"{', '.join(sorted(overlap))}"
            )
        merged.update(fields)

    schema = yaml.safe_load(
        (TAXONOMY_DIR / "knowledge_schema.yaml").read_text(encoding="utf-8")
    )
    required = set(schema["concept_card_types"][card_type]["required_fields"])
    missing = required - merged.keys()
    if missing:
        raise ValueError(
            f"Concept Card 필수 필드가 없습니다: {', '.join(sorted(missing))}"
        )
    # Category는 Teacher 자유 텍스트가 아니라 파이프라인 연결 키입니다.
    merged["category"] = category

    card = {
        "schema_version": schema["schema_version"],
        "domain": schema["domain"],
        "concept_card_types": {card_type: merged},
    }
    return write_yaml(CONCEPT_CARD_DIR / f"{concept_id}.yaml", card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("concept_id")
    parser.add_argument("--category", default="failure_modes")
    parser.add_argument("--teacher", default="gpt")
    parser.add_argument("--card-type")
    args = parser.parse_args()

    output = build_concept_card(
        args.category,
        args.concept_id,
        args.teacher,
        args.card_type,
    )
    print(f"Concept Card saved to: {output}")

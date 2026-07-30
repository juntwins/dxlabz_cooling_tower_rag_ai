from __future__ import annotations

import re
import shutil
from typing import Any

import yaml

from project_config import (
    CONCEPT_CARD_DIR,
    QUESTIONS_DIR,
    RAW_KNOWLEDGE_DIR,
    RAW_RESPONSE_DIR,
    SEEDS_DIR,
    TAXONOMY_DIR,
    VECTOR_DB_DIR,
    COLLECTION_NAME,
)


BASE_TAXONOMY_PATH = TAXONOMY_DIR / "cooling_tower_taxonomy.yaml"
CUSTOM_CATEGORIES_PATH = TAXONOMY_DIR / "custom_categories.yaml"
CATEGORY_MAPPINGS_PATH = TAXONOMY_DIR / "category_mappings.yaml"
CATEGORY_RULES_PATH = TAXONOMY_DIR / "category_rules.yaml"
DELETED_CATEGORIES_PATH = TAXONOMY_DIR / "deleted_categories.yaml"


def load_all_categories() -> list[dict[str, Any]]:
    base = yaml.safe_load(BASE_TAXONOMY_PATH.read_text(encoding="utf-8")) or {}
    custom = yaml.safe_load(CUSTOM_CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    deleted = yaml.safe_load(DELETED_CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    deleted_ids = set(deleted.get("category_ids", []))
    return [
        item
        for item in list(base.get("categories", [])) + list(custom.get("categories", []))
        if item.get("id") not in deleted_ids
    ]


def add_custom_category(
    category_id: str,
    name: str,
    purpose: str,
) -> None:
    category_id = category_id.strip()
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", category_id):
        raise ValueError("Category ID는 소문자 snake_case 형식이어야 합니다.")
    if not name.strip() or not purpose.strip():
        raise ValueError("Category 이름과 목적을 입력해야 합니다.")
    base = yaml.safe_load(BASE_TAXONOMY_PATH.read_text(encoding="utf-8")) or {}
    custom = yaml.safe_load(CUSTOM_CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    all_defined_ids = {
        str(item["id"])
        for item in list(base.get("categories", []))
        + list(custom.get("categories", []))
    }
    if category_id in all_defined_ids:
        raise ValueError(f"이미 존재하는 Category입니다: {category_id}")

    data = custom
    categories = data.setdefault("categories", [])
    categories.append(
        {
            "id": category_id,
            "name": name.strip(),
            "purpose": purpose.strip(),
            "seed_generation": {
                "objective": "comprehensive",
                "scope": [],
                "expected_seed_examples": [],
            },
        }
    )
    _write_yaml(CUSTOM_CATEGORIES_PATH, data)


def delete_category(category_id: str) -> dict[str, int]:
    known_ids = {str(item["id"]) for item in load_all_categories()}
    if category_id not in known_ids:
        raise ValueError(f"존재하지 않는 Category입니다: {category_id}")

    counts = {"files": 0, "cards": 0, "vectors": 0}

    custom = yaml.safe_load(CUSTOM_CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    custom["categories"] = [
        item for item in custom.get("categories", []) if item.get("id") != category_id
    ]
    _write_yaml(CUSTOM_CATEGORIES_PATH, custom)

    deleted = yaml.safe_load(DELETED_CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    deleted_ids = set(deleted.get("category_ids", []))
    deleted_ids.add(category_id)
    _write_yaml(DELETED_CATEGORIES_PATH, {"category_ids": sorted(deleted_ids)})

    for path in (
        QUESTIONS_DIR / f"{category_id}_seed_teacher_prompt.md",
        SEEDS_DIR / f"{category_id}.yaml",
    ):
        if path.exists():
            path.unlink()
            counts["files"] += 1

    for directory in (
        QUESTIONS_DIR / "details" / category_id,
        RAW_RESPONSE_DIR / category_id,
        RAW_KNOWLEDGE_DIR / category_id,
    ):
        if directory.exists():
            counts["files"] += sum(1 for path in directory.rglob("*") if path.is_file())
            shutil.rmtree(directory)

    for card_path in CONCEPT_CARD_DIR.glob("*.yaml"):
        try:
            data = yaml.safe_load(card_path.read_text(encoding="utf-8")) or {}
            cards = data.get("concept_card_types", {})
            card = next(iter(cards.values())) if isinstance(cards, dict) and cards else {}
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(card, dict) and card.get("category") == category_id:
            card_path.unlink()
            counts["cards"] += 1

    if VECTOR_DB_DIR.exists():
        import chromadb

        client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        try:
            collection = client.get_collection(COLLECTION_NAME)
            result = collection.get(where={"category": category_id})
            counts["vectors"] = len(result.get("ids") or [])
            if counts["vectors"]:
                collection.delete(where={"category": category_id})
        except Exception:
            pass

    for config_path, root_key in (
        (CATEGORY_MAPPINGS_PATH, "category_to_card_type"),
        (CATEGORY_RULES_PATH, "category_allowed_card_types"),
    ):
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        values = data.get(root_key, {})
        if isinstance(values, dict) and category_id in values:
            del values[category_id]
            _write_yaml(config_path, data)

    return counts


def load_category_rules() -> dict[str, list[str]]:
    data = yaml.safe_load(CATEGORY_RULES_PATH.read_text(encoding="utf-8")) or {}
    rules = data.get("category_allowed_card_types", {})
    return {
        str(category): [str(card_type) for card_type in card_types]
        for category, card_types in rules.items()
    }


def _write_yaml(path, data: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

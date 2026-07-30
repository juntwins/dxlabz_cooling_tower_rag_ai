from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from category_manager import load_all_categories
from pipeline_utils import parse_yaml_response, validate_seed_repository
from project_config import (
    CONCEPT_CARD_DIR,
    QUESTIONS_DIR,
    RAW_KNOWLEDGE_DIR,
    RAW_RESPONSE_DIR,
    SEEDS_DIR,
)


@dataclass
class SeedNode:
    category: str
    concept_id: str
    name: str
    priority: str
    description: str
    detail_questions: list[Path]
    detail_responses: list[Path]
    concept_card: Path
    vectorized: bool

    @property
    def stage(self) -> str:
        if self.vectorized:
            return "vectorized"
        if self.concept_card.exists():
            return "card"
        if self.detail_responses:
            return "response"
        if self.detail_questions:
            return "question"
        return "seed"


@dataclass
class CategoryNode:
    category_id: str
    name: str
    first_question: Path
    first_responses: list[Path]
    seed_repository: Path
    seeds: list[SeedNode]


def load_taxonomy_categories() -> list[tuple[str, str]]:
    return [
        (str(item["id"]), str(item.get("name", item["id"])))
        for item in load_all_categories()
    ]


def load_seed_items(category: str) -> list[dict[str, Any]]:
    path = SEEDS_DIR / f"{category}.yaml"
    if not path.exists():
        return []
    try:
        data = parse_yaml_response(path.read_text(encoding="utf-8"))
        return validate_seed_repository(data, category)
    except Exception:
        return []


def load_knowledge_tree(vectorized_ids: set[str]) -> list[CategoryNode]:
    categories: list[CategoryNode] = []
    for category_id, category_name in load_taxonomy_categories():
        seeds: list[SeedNode] = []
        for item in load_seed_items(category_id):
            concept_id = str(item["concept_id"])
            response_dir = RAW_KNOWLEDGE_DIR / category_id / concept_id
            question_dir = QUESTIONS_DIR / "details" / category_id / concept_id
            section_responses = (
                sorted(response_dir.glob("*/*.yaml"))
                if response_dir.exists()
                else []
            )
            legacy_responses = (
                sorted(response_dir.glob("*.yaml"))
                if response_dir.exists()
                else []
            )
            seeds.append(
                SeedNode(
                    category=category_id,
                    concept_id=concept_id,
                    name=str(item.get("name", concept_id)),
                    priority=str(item.get("priority", "unknown")),
                    description=str(item.get("short_description", "")),
                    detail_questions=(
                        sorted(question_dir.glob("*.md"))
                        if question_dir.exists()
                        else []
                    ),
                    detail_responses=section_responses or legacy_responses,
                    concept_card=CONCEPT_CARD_DIR / f"{concept_id}.yaml",
                    vectorized=concept_id in vectorized_ids,
                )
            )

        first_response_dir = RAW_RESPONSE_DIR / category_id
        categories.append(
            CategoryNode(
                category_id=category_id,
                name=category_name,
                first_question=(
                    QUESTIONS_DIR / f"{category_id}_seed_teacher_prompt.md"
                ),
                first_responses=(
                    sorted(first_response_dir.glob("*.yaml"))
                    if first_response_dir.exists()
                    else []
                ),
                seed_repository=SEEDS_DIR / f"{category_id}.yaml",
                seeds=seeds,
            )
        )
    return categories


def build_tree_dot(categories: list[CategoryNode]) -> str:
    lines = [
        "digraph KnowledgeTree {",
        'graph [rankdir="LR", bgcolor="transparent", pad="0.2", nodesep="0.25", ranksep="0.55"];',
        'node [shape="box", style="rounded,filled", fontname="Arial", fontsize="10", color="#CBD5E1"];',
        'edge [color="#94A3B8", arrowsize="0.65"];',
        'root [label="Cooling Tower\\nKnowledge Base", fillcolor="#0F172A", fontcolor="white"];',
    ]

    for category_index, category in enumerate(categories):
        category_node = f"category_{category_index}"
        lines.append(
            f'{category_node} [label="{_escape(category.name)}\\n'
            f'({category.category_id})", fillcolor="#DBEAFE"];'
        )
        lines.append(f"root -> {category_node};")

        if category.first_question.exists():
            question_node = f"{category_node}_q1"
            lines.append(
                f'{question_node} [label="1차 질문", fillcolor="#E0E7FF"];'
            )
            lines.append(f"{category_node} -> {question_node};")

        if category.first_responses:
            response_node = f"{category_node}_r1"
            teachers = ", ".join(path.stem for path in category.first_responses)
            lines.append(
                f'{response_node} [label="1차 응답\\n{_escape(teachers)}", '
                'fillcolor="#EDE9FE"];'
            )
            lines.append(f"{category_node} -> {response_node};")

        seed_root = f"{category_node}_seeds"
        lines.append(
            f'{seed_root} [label="Seed Repository\\n{len(category.seeds)}개", '
            'fillcolor="#FEF3C7"];'
        )
        lines.append(f"{category_node} -> {seed_root};")

        for seed_index, seed in enumerate(category.seeds):
            seed_node = f"{category_node}_seed_{seed_index}"
            color = {
                "seed": "#FEF3C7",
                "question": "#FFEDD5",
                "response": "#EDE9FE",
                "card": "#DCFCE7",
                "vectorized": "#BBF7D0",
            }[seed.stage]
            lines.append(
                f'{seed_node} [label="{_escape(seed.name)}\\n'
                f'{_escape(seed.concept_id)}\\n우선순위: {_escape(seed.priority)}", '
                f'fillcolor="{color}"];'
            )
            lines.append(f"{seed_root} -> {seed_node};")

            previous = seed_node
            if seed.detail_questions:
                node = f"{seed_node}_q2"
                lines.append(
                    f'{node} [label="2차 질문\\n{len(seed.detail_questions)}개", '
                    'fillcolor="#FFEDD5"];'
                )
                lines.append(f"{previous} -> {node};")
                previous = node
            if seed.detail_responses:
                node = f"{seed_node}_r2"
                teachers = sorted(
                    {
                        path.parent.name
                        for path in seed.detail_responses
                        if path.parent.name != seed.concept_id
                    }
                )
                lines.append(
                    f'{node} [label="2차 응답\\n{len(seed.detail_responses)}개'
                    f' · {_escape(", ".join(teachers))}", '
                    'fillcolor="#EDE9FE"];'
                )
                lines.append(f"{previous} -> {node};")
                previous = node
            if seed.concept_card.exists():
                node = f"{seed_node}_card"
                lines.append(
                    f'{node} [label="Concept Card", fillcolor="#DCFCE7"];'
                )
                lines.append(f"{previous} -> {node};")
                previous = node
            if seed.vectorized:
                node = f"{seed_node}_vector"
                lines.append(
                    f'{node} [label="Vector DB", fillcolor="#86EFAC"];'
                )
                lines.append(f"{previous} -> {node};")

    lines.append("}")
    return "\n".join(lines)


def _escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )

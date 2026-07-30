import argparse
from pathlib import Path

import yaml

from pipeline_utils import DETAIL_SECTIONS, load_category_card_types, load_seed
from project_config import QUESTIONS_DIR, SEEDS_DIR
from student_client import refine_teacher_prompt


def build_section_prompt(
    category: str,
    concept_id: str,
    section: str,
    fields: list[str],
) -> str:
    seed_path = SEEDS_DIR / f"{category}.yaml"
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed repository not found: {seed_path}")

    seed = load_seed(seed_path, concept_id, expected_category=category)
    seed_yaml = yaml.safe_dump(seed, allow_unicode=True, sort_keys=False)
    fields_yaml = "\n".join(f"    {field}: ..." for field in fields)
    return f"""\
You are a senior cooling tower engineering teacher.

Deeply investigate only this section of the selected first-round Seed.
Use the Seed as the scope boundary and do not replace it with another topic.

Selected Seed:
```yaml
{seed_yaml}```

Section: {section}
Fields to research: {", ".join(fields)}

Return valid YAML only in this exact structure:

concept_id: {concept_id}
section: {section}
fields:
{fields_yaml}

Depth requirements:
1. Explain mechanisms and engineering reasoning, not just short labels.
2. For list fields, provide distinct and sufficiently detailed items.
3. Connect symptoms, causes, checks, or actions to operating consequences where relevant.
4. Distinguish generally applicable knowledge from plant-specific information.
5. Do not invent plant-specific thresholds, alarms, or procedures.
6. Include limitations or uncertainty in the requested field when applicable.
7. Return only the requested fields; do not create the full Concept Card.
8. Return YAML only, without Markdown fences or extra explanations.
9. If category is requested, its value must be exactly "{category}".
"""


def save_detail_prompts(
    category: str,
    concept_id: str,
    student_model: str | None = None,
    card_type: str | None = None,
) -> list[Path]:
    card_type = card_type or load_category_card_types().get(category)
    if not card_type:
        raise ValueError(f"지원하지 않는 Concept Card category입니다: {category}")

    output_dir = QUESTIONS_DIR / "details" / category / concept_id
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for section, fields in DETAIL_SECTIONS[card_type]:
        prompt = build_section_prompt(category, concept_id, section, fields)
        if student_model:
            prompt = refine_teacher_prompt(prompt, student_model)

        output = output_dir / f"{section}.md"
        output.write_text(prompt, encoding="utf-8")
        outputs.append(output)

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("concept_id")
    parser.add_argument("--category", default="failure_modes")
    parser.add_argument("--student-model")
    parser.add_argument("--card-type")
    args = parser.parse_args()

    outputs = save_detail_prompts(
        args.category,
        args.concept_id,
        args.student_model,
        args.card_type,
    )
    print(f"Detail Teacher prompts saved: {len(outputs)}")
    for output in outputs:
        print(f"  - {output}")

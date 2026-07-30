import argparse
from pathlib import Path

from project_config import QUESTIONS_DIR, RAW_KNOWLEDGE_DIR
from teacher_client import TeacherConnector


def collect_detail_knowledge(
    category: str,
    concept_id: str,
    teacher_name: str,
    model_name: str | None = None,
) -> list[Path]:
    prompt_dir = QUESTIONS_DIR / "details" / category / concept_id
    prompt_paths = sorted(prompt_dir.glob("*.md"))
    if not prompt_paths:
        raise FileNotFoundError(f"Detail prompts not found: {prompt_dir}")

    teacher = TeacherConnector(teacher_name, model_name)
    output_dir = RAW_KNOWLEDGE_DIR / category / concept_id / teacher_name
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for index, prompt_path in enumerate(prompt_paths, start=1):
        print(f"[{index}/{len(prompt_paths)}] Calling Teacher: {prompt_path.stem}")
        response = teacher.ask(prompt_path.read_text(encoding="utf-8"))
        output = output_dir / f"{prompt_path.stem}.yaml"
        output.write_text(response, encoding="utf-8")
        outputs.append(output)
        print(f"  Saved: {output}")

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("concept_id")
    parser.add_argument("--category", default="failure_modes")
    parser.add_argument("--teacher", default="gpt")
    parser.add_argument("--model")
    args = parser.parse_args()

    outputs = collect_detail_knowledge(
        args.category,
        args.concept_id,
        args.teacher,
        args.model,
    )
    print(f"Detailed Teacher responses saved: {len(outputs)}")

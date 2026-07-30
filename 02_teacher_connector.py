import argparse
from pathlib import Path

from project_config import QUESTIONS_DIR, RAW_RESPONSE_DIR
from teacher_client import TeacherConnector


def collect_teacher_response(
    category: str,
    teacher_name: str,
    model_name: str | None = None,
) -> Path:
    prompt_path = QUESTIONS_DIR / f"{category}_seed_teacher_prompt.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    response = TeacherConnector(teacher_name, model_name).ask(
        prompt_path.read_text(encoding="utf-8")
    )
    output = RAW_RESPONSE_DIR / category / f"{teacher_name}.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(response, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", nargs="?", default="failure_modes")
    parser.add_argument("--teacher", default="gpt")
    parser.add_argument("--model")
    args = parser.parse_args()

    output = collect_teacher_response(args.category, args.teacher, args.model)
    print(f"Saved response to: {output}")

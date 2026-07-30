import argparse
from pathlib import Path

import yaml

from category_manager import load_all_categories
from project_config import (
    PROJECT_DIR,
    QUESTIONS_DIR,
    RAW_RESPONSE_DIR,
    TAXONOMY_DIR,
)
from student_client import refine_teacher_prompt


class StudentAgent:
    """Create the first Teacher question from the taxonomy and prompt template."""

    def __init__(self) -> None:
        self.taxonomy_path = TAXONOMY_DIR / "cooling_tower_taxonomy.yaml"
        self.seed_prompt_path = PROJECT_DIR / "prompts" / "seed_generation_prompt.md"

    @staticmethod
    def load_text(path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Cannot find file: {path}")
        return path.read_text(encoding="utf-8")

    def build_seed_teacher_prompt(self, category: str) -> str:
        template = self.load_text(self.seed_prompt_path)
        taxonomy_data = yaml.safe_load(self.load_text(self.taxonomy_path))
        taxonomy_data["categories"] = load_all_categories()
        taxonomy = yaml.safe_dump(
            taxonomy_data,
            allow_unicode=True,
            sort_keys=False,
        )
        return f"""\
{template}

Selected category:
{category}

Domain taxonomy:
```yaml
{taxonomy}
```
"""

    def generate_seed_teacher_prompt(
        self,
        category: str,
        student_model: str | None = None,
    ) -> Path:
        prompt = self.build_seed_teacher_prompt(category)
        if student_model:
            prompt = refine_teacher_prompt(prompt, student_model)

        output_path = QUESTIONS_DIR / f"{category}_seed_teacher_prompt.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(prompt, encoding="utf-8")
        return output_path

    @staticmethod
    def create_teacher_response_file(
        category: str,
        teacher_name: str,
    ) -> Path:
        output_path = RAW_RESPONSE_DIR / category / f"{teacher_name}.yaml"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not output_path.exists():
            output_path.write_text(
                f"# {teacher_name} response for category: {category}\n",
                encoding="utf-8",
            )
        return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", nargs="?", default="failure_modes")
    parser.add_argument("--student-model")
    args = parser.parse_args()

    agent = StudentAgent()
    output = agent.generate_seed_teacher_prompt(args.category, args.student_model)
    print(f"Teacher prompt: {output}")

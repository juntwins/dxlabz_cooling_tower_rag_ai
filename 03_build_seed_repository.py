import argparse
from pathlib import Path

from pipeline_utils import (
    parse_yaml_response,
    validate_seed_repository,
    write_yaml,
)
from project_config import RAW_RESPONSE_DIR, SEEDS_DIR


def build_seed_repository(category: str, teacher_name: str) -> Path:
    response_path = RAW_RESPONSE_DIR / category / f"{teacher_name}.yaml"
    if not response_path.exists():
        raise FileNotFoundError(f"Teacher response not found: {response_path}")

    data = parse_yaml_response(response_path.read_text(encoding="utf-8"))
    validate_seed_repository(data, expected_category=category)
    return write_yaml(SEEDS_DIR / f"{category}.yaml", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("category", nargs="?", default="failure_modes")
    parser.add_argument("--teacher", default="gpt")
    args = parser.parse_args()

    output = build_seed_repository(args.category, args.teacher)
    print(f"Seed repository saved to: {output}")

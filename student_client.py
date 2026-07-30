from langchain_ollama import ChatOllama


def refine_teacher_prompt(base_prompt: str, model_name: str) -> str:
    """Add a local Student model's draft to an authoritative Teacher prompt."""
    instruction = f"""\
You are a Student Knowledge Acquisition Planner.

Rewrite the Teacher prompt below so an external Teacher model can answer it
accurately and in the requested YAML structure.

Rules:
1. Do not answer the engineering question yourself.
2. Preserve the selected category, Seed, required fields, and output structure.
3. Do not remove safety or uncertainty requirements.
4. Return only the rewritten Teacher prompt.
5. Do not wrap the prompt in Markdown code fences.

[Teacher prompt to improve]
{base_prompt}
"""
    response = ChatOllama(model=model_name, temperature=0).invoke(instruction)
    student_draft = response.content
    if not isinstance(student_draft, str) or not student_draft.strip():
        raise ValueError("Student 모델이 빈 질문지를 반환했습니다.")

    return f"""\
You are the external senior Teacher model.

Follow the authoritative requirements below. A local Student model has also
provided a draft. The draft may be a proposed prompt, preliminary answer, or
incomplete YAML. Review it critically; correct, expand, or reject it as needed.
Do not merely summarize the Student draft.

[Authoritative requirements]
{base_prompt}

[Student draft from {model_name}]
{student_draft.strip()}

[Teacher task]
Produce the final response required by the authoritative requirements.
""".strip() + "\n"

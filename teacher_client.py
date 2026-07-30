import os

from dotenv import load_dotenv

from project_config import ENV_PATH, TEACHER_DEFAULT_MODELS


class TeacherConnector:
    def __init__(self, teacher_name: str, model_name: str | None = None):
        load_dotenv(ENV_PATH)
        self.teacher_name = teacher_name.lower().strip()

        if self.teacher_name == "gpt":
            from openai import OpenAI

            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        elif self.teacher_name == "claude":
            from anthropic import Anthropic

            self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif self.teacher_name == "gemini":
            import google.generativeai as genai

            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            self.client = genai.GenerativeModel("gemini-1.5-flash")
        else:
            raise ValueError(f"Unsupported teacher model: {teacher_name}")

        self.model = model_name or TEACHER_DEFAULT_MODELS[self.teacher_name]
        if self.teacher_name == "gemini" and model_name:
            self.client = genai.GenerativeModel(self.model)

    def ask(self, prompt: str) -> str:
        if self.teacher_name == "gpt":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a senior cooling tower engineering teacher.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
            )
            return response.choices[0].message.content

        if self.teacher_name == "claude":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                temperature=0,
                system="You are a senior cooling tower engineering teacher.",
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        response = self.client.generate_content(prompt)
        return response.text

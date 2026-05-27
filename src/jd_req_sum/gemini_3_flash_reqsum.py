import os

try:
    from google import genai
    from google.genai import types
except ModuleNotFoundError:
    genai = None
    types = None

DEFAULT_MODEL_NAME = "gemini-3-flash-preview"
SYSTEM_PROMPT = """
You are an expert in text analysis.
Your task is to read a list of skill-related or requirement-related sentences that belong to the same cluster
and summarize them into a single representative sentence.

Requirements:
- Produce an abstractive summary.
- Keep only one core requirement or skill.
- Prefer the most common phrasing if there are synonymous expressions.
- Do not add explanation or commentary.
- Output exactly one concise line.
""".strip()


class Gemini3FlashReqSum:
    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        if genai is None or types is None:
            raise ModuleNotFoundError("Thiếu package 'google-genai'. Hãy cài dependency này để dùng Gemini SDK.")

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Thiếu Gemini API key. Hãy truyền api_key hoặc đặt biến môi trường GEMINI_API_KEY.")

        self.model_name = model_name
        self.client = genai.Client(
            api_key=self.api_key,
            http_options={"api_version": "v1alpha"},
        )

    def summarize(self, text: str) -> str:
        prompt = self._build_prompt(text)
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                top_p=0.95,
                top_k=20,
                max_output_tokens=128,
            ),
        )
        if not getattr(response, "text", None):
            raise ValueError(f"Gemini response không có text output: {response}")
        return response.text.strip()

    def _build_prompt(self, text: str) -> str:
        return f"Clustered requirement text:\n{text}\n\nReturn one concise summary line only."


def main() -> None:
    model = Gemini3FlashReqSum()
    sample_text = """
    excellent communication and stakeholder management skills
    good ability to use and communicate in english
    kỹ năng làm việc nhóm giao tiếp hiệu quả và đọc hiểu tài liệu tiếng anh
    excellent communication and collaboration skills
    """
    print(model.summarize(sample_text))


if __name__ == "__main__":
    main()

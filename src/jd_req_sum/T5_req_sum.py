from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, T5TokenizerFast

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "t5"
DEFAULT_TASK_PREFIX = "summarize skill: "


def resolve_device(device: str = "auto") -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA không khả dụng nhưng bạn đang chọn device='cuda'.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class T5ReqSum:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        task_prefix: str = DEFAULT_TASK_PREFIX,
        max_input_length: int = 512,
        max_target_length: int = 64,
        num_beams: int = 4,
        device: str = "auto",
    ) -> None:
        self.model_path = str(model_path)
        self.task_prefix = task_prefix
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.num_beams = num_beams
        self.device = resolve_device(device)

        self.tokenizer = T5TokenizerFast.from_pretrained(self.model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()

    def summarize(self, text: str) -> str:
        inputs = self.tokenizer(
            f"{self.task_prefix}{text}",
            max_length=self.max_input_length,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_length=self.max_target_length,
                num_beams=self.num_beams,
                early_stopping=True,
            )

        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()


def main() -> None:
    model = T5ReqSum()
    sample_text = """
    Experience with Python, FastAPI, REST API design, PostgreSQL, Docker,
    and writing clean backend services for production systems.
    """
    print(model.summarize(sample_text))


if __name__ == "__main__":
    main()

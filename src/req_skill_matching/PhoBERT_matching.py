from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "PhoBERT"


def resolve_device(device: str = "auto") -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA không khả dụng nhưng bạn đang chọn device='cuda'.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PhoBERTMatching:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_length: int = 256,
        device: str = "auto",
    ) -> None:
        self.model_path = str(model_path)
        self.max_length = max_length
        self.device = resolve_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, req: str, skill: str) -> dict[str, float | int | list[float]]:
        encoded = self.tokenizer(
            req,
            skill,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
            predicted_label = int(torch.argmax(probabilities).item())

        return {
            "label": predicted_label,
            "score": float(probabilities[predicted_label].item()),
            "scores": [float(value) for value in probabilities.tolist()],
        }


def main() -> None:
    model = PhoBERTMatching()
    sample_req = "Experience building backend APIs with Python and FastAPI."
    sample_skill = "Python backend development with RESTful API."
    print(model.predict(sample_req, sample_skill))


if __name__ == "__main__":
    main()

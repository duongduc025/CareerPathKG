from pathlib import Path

import joblib
import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "tfidf-xgboost"
DEFAULT_VECTORIZER_PATH = DEFAULT_MODEL_DIR / "tfidf_vectorizer.joblib"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "Stacking_(XGBoost_meta-model).joblib"


class XGBoostMatching:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        vectorizer_path: str | Path = DEFAULT_VECTORIZER_PATH,
        separator: str = " [SEP] ",
    ) -> None:
        try:
            import xgboost  # noqa: F401
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Thiếu package 'xgboost'. Cài dependency này để load artifact matching hiện tại."
            ) from exc

        self.model_path = str(model_path)
        self.vectorizer_path = str(vectorizer_path)
        self.separator = separator

        self.vectorizer = joblib.load(self.vectorizer_path)
        self.model = joblib.load(self.model_path)

    def predict(self, req: str, skill: str) -> dict[str, float | int | list[float]]:
        text = self._build_text(req, skill)
        features = self.vectorizer.transform([text])

        label = int(self.model.predict(features)[0])
        probabilities = self._predict_proba(features)

        result = {
            "label": label,
            "score": float(probabilities[label]) if probabilities is not None else 1.0,
        }
        if probabilities is not None:
            result["scores"] = [float(value) for value in probabilities.tolist()]
        return result

    def _build_text(self, req: str, skill: str) -> str:
        return f"{req}{self.separator}{skill}"

    def _predict_proba(self, features) -> np.ndarray | None:
        # Bài toán này là nhị phân 0/1. Nếu model không có `predict_proba`
        # thì dùng `decision_function` và sigmoid để đổi score sang xác suất lớp 1.
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(features)[0]

        if hasattr(self.model, "decision_function"):
            score = float(np.ravel(self.model.decision_function(features))[0])
            positive = 1 / (1 + np.exp(-score))
            return np.array([1 - positive, positive], dtype=float)

        return None


def main() -> None:
    model = XGBoostMatching()
    sample_req = "Experience building backend APIs with Python and FastAPI."
    sample_skill = "Python backend development with RESTful API."
    print(model.predict(sample_req, sample_skill))


if __name__ == "__main__":
    main()

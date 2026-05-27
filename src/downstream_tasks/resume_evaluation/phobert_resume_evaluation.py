from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .data import SAMPLE_CV_SKILLS, SAMPLE_JOB_NODE
except ImportError:
    from data import SAMPLE_CV_SKILLS, SAMPLE_JOB_NODE

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "req_skill_matching" / "PhoBERT"


class PhoBERTResumeEvaluation:
    STRENGTH_THRESHOLD = 0.70
    WEAKNESS_THRESHOLD = 0.40

    RUBRIC = [
        (0.8, 1.01, 0.95, "Muc do phu hop rat cao", "Ban da phu hop voi hau het cac yeu cau cua vi tri nay!"),
        (0.5, 0.8, 0.75, "Muc do phu hop cao", "Ban phu hop tot voi phan lon yeu cau cua vi tri nay."),
        (0.25, 0.5, 0.5, "Muc do phu hop kha", "Ban co nen tang tot nhung can bo sung them ky nang."),
        (0.0, 0.25, 0.25, "Muc do phu hop trung binh", "Ban moi chi bat dau lam quen voi nhung yeu cau cua vi tri."),
    ]

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_length: int = 512,
        device: str = "auto",
    ) -> None:
        self.model_path = str(model_path)
        self.max_length = max_length
        self.device = self._resolve_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_device(self, device: str) -> torch.device:
        if device == "cpu":
            return torch.device("cpu")
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA khong kha dung nhung ban dang chon device='cuda'.")
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _skill_match_score(self, cv_skill: str, jd_skill: str) -> float:
        tokens = self.tokenizer(
            jd_skill,
            cv_skill,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
        )
        tokens = {key: value.to(self.device) for key, value in tokens.items()}

        with torch.no_grad():
            logits = self.model(**tokens).logits
            probs = F.softmax(logits, dim=-1)[0]
        return float(probs[1].item())

    def _evaluate_scores(self, cv_skills: list[str], jd_skills: list[dict[str, Any]]) -> dict[str, Any]:
        cluster_results: dict[str, float] = {}
        detailed_scores: dict[str, list[dict[str, float | str]]] = {}
        total_score = 0.0

        for cluster in jd_skills:
            cluster_name = cluster["cluster"]
            cluster_weight = float(cluster["weight"])

            cluster_total = 0.0
            skill_details: list[dict[str, float | str]] = []

            for skill in cluster["skills"]:
                jd_name = str(skill["name"])
                skill_weight = float(skill["weight"])

                scores = [self._skill_match_score(cv_skill, jd_name) for cv_skill in cv_skills]
                best_score = max(scores) if scores else 0.0

                cluster_total += best_score * skill_weight
                total_score += best_score * skill_weight * cluster_weight

                skill_details.append({"name": jd_name, "score": best_score})

            cluster_weight_sum = sum(float(item["weight"]) for item in cluster["skills"])
            cluster_results[cluster_name] = cluster_total / cluster_weight_sum if cluster_weight_sum > 0 else 0.0
            detailed_scores[cluster_name] = skill_details

        return {
            "total_score": total_score,
            "cluster_scores": cluster_results,
            "detailed_scores": detailed_scores,
        }

    def _generate_feedback(self, results: dict[str, Any]) -> dict[str, Any]:
        total_score = float(results["total_score"])
        cluster_scores = results["cluster_scores"]
        detailed_scores = results["detailed_scores"]

        final_level = ""
        final_feedback = ""
        display_score = 0.0

        for min_score, max_score, display, level, feedback in self.RUBRIC:
            if min_score <= total_score < max_score:
                final_level = level
                final_feedback = feedback
                display_score = display
                break

        strengths: list[str] = []
        weaknesses: list[str] = []
        for skills in detailed_scores.values():
            for skill in skills:
                if skill["score"] >= self.STRENGTH_THRESHOLD:
                    strengths.append(str(skill["name"]))
                elif skill["score"] <= self.WEAKNESS_THRESHOLD:
                    weaknesses.append(str(skill["name"]))

        strong_clusters = [name for name, score in cluster_scores.items() if score >= self.STRENGTH_THRESHOLD]
        weak_clusters = [name for name, score in cluster_scores.items() if score <= self.WEAKNESS_THRESHOLD]

        cluster_summary_parts: list[str] = []
        if strong_clusters:
            cluster_summary_parts.append(f"Ban manh o nhom: {', '.join(strong_clusters)}.")
        if weak_clusters:
            cluster_summary_parts.append(f"Ban can cai thien o nhom: {', '.join(weak_clusters)}.")
        cluster_summary = " ".join(cluster_summary_parts) if cluster_summary_parts else "Khong co diem manh yeu ro ret."

        return {
            "final_score_raw": total_score,
            "final_score_display": display_score,
            "final_level": final_level,
            "general_feedback": final_feedback,
            "cluster_summary": cluster_summary,
            "strengths": strengths or ["-"],
            "weaknesses": weaknesses or ["-"],
            "cluster_scores_percent": {name: float(score) * 100.0 for name, score in cluster_scores.items()},
        }

    def _create_radar_chart(self, scores: dict[str, float]) -> bytes:
        labels = list(scores.keys())
        values = list(scores.values())
        count = len(labels)

        angles = np.linspace(0, 2 * np.pi, count, endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        ax.plot(angles, values, color="blue", linewidth=2)
        ax.fill(angles, values, color="blue", alpha=0.3)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(["25%", "50%", "75%", "100%"])
        ax.set_ylim(0, 100)

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        plt.close(fig)
        buffer.seek(0)
        return buffer.read()

    def process(self, cv_skills: list[str], jd_skills: list[dict[str, Any]]) -> dict[str, Any]:
        results = self._evaluate_scores(cv_skills, jd_skills)
        feedback = self._generate_feedback(results)
        radar_chart = self._create_radar_chart(feedback["cluster_scores_percent"])

        return {
            "score_raw": feedback["final_score_raw"],
            "score_display": feedback["final_score_display"],
            "level": feedback["final_level"],
            "feedback_general": feedback["general_feedback"],
            "feedback_cluster": feedback["cluster_summary"],
            "strengths": feedback["strengths"],
            "weaknesses": feedback["weaknesses"],
            "cluster_scores": feedback["cluster_scores_percent"],
            "radar_chart_image": radar_chart,
        }


def build_grouped_requirements(job_node: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for requirement in job_node["requirements"]:
        category = requirement["category"]
        grouped.setdefault(category, []).append(
            {
                "name": requirement["name"],
                "weight": float(requirement["weight"]),
            }
        )

    total_by_category = {
        category: sum(item["weight"] for item in items)
        for category, items in grouped.items()
    }
    total_all = sum(total_by_category.values()) or 1.0

    output: list[dict[str, Any]] = []
    for category, items in grouped.items():
        category_total = total_by_category[category] or 1.0
        output.append(
            {
                "cluster": category,
                "weight": total_by_category[category] / total_all,
                "skills": [
                    {
                        "name": item["name"],
                        "weight": item["weight"] / category_total,
                    }
                    for item in items
                ],
            }
        )
    return output


def main() -> None:
    model_path = DEFAULT_MODEL_PATH
    if not model_path.exists():
        print(f"Khong tim thay model: {model_path}")
        return

    evaluator = PhoBERTResumeEvaluation(model_path=model_path)
    jd_skills = build_grouped_requirements(SAMPLE_JOB_NODE)
    results = evaluator.process(SAMPLE_CV_SKILLS, jd_skills)

    print("Diem raw:", results["score_raw"])
    print("Diem hien thi:", results["score_display"])
    print("Level:", results["level"])
    print("Nhan xet:", results["feedback_general"])
    print("Nhan xet nhom:", results["feedback_cluster"])
    print("Diem manh:", results["strengths"])
    print("Diem yeu:", results["weaknesses"])

    output_path = Path(__file__).resolve().parent / "phobert_radar_chart.png"
    output_path.write_bytes(results["radar_chart_image"])
    print(f"Da luu radar chart -> {output_path}")


if __name__ == "__main__":
    main()

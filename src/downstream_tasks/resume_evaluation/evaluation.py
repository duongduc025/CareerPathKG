from __future__ import annotations

from typing import Any, Dict, List

from data import SAMPLE_CATEGORY_WEIGHTS, SAMPLE_CV_SKILLS, SAMPLE_JOB_NODE
from loguru import logger


class ResumeEvaluator:
    """CV assessment against one CareerPathKG job node.

    This file is intentionally a mock/pseudocode implementation of Algorithm 1
    in the paper. It does not load a real model. The function f_match() keeps
    the same contract as the paper: f_match(requirement, skill) in {0, 1}.
    """

    def f_match(self, requirement: str, cv_skill: str) -> int:
        """Binary f_match(requirement, skill) from the paper."""
        return f_match_mock(requirement, cv_skill)

    def requirement_frequency(self, requirement: str, cv_skills: List[str]) -> int:
        """freq(r) = max_s f_match(r, s)."""
        matches = [self.f_match(requirement, cv_skill) for cv_skill in cv_skills]
        return max(matches) if matches else 0

    def evaluate_node_scores(
        self,
        cv_skills: List[str],
        job_node: Dict[str, Any],
        category_weights: Dict[str, float],
    ) -> Dict[str, Any]:
        """Compute Score(Ru, vi) for one CV and one CareerPathKG job node."""
        total_score = 0.0
        category_scores: Dict[str, float] = {}
        requirement_matches: List[Dict[str, Any]] = []

        for requirement in job_node["requirements"]:
            requirement_name = requirement["name"]
            category = requirement["category"]
            requirement_weight = requirement["weight"]
            category_weight = category_weights.get(category, 1.0)

            freq = self.requirement_frequency(requirement_name, cv_skills)
            contribution = category_weight * requirement_weight * freq

            category_scores.setdefault(category, 0.0)
            category_scores[category] += requirement_weight * freq
            total_score += contribution

            requirement_matches.append(
                {
                    "name": requirement_name,
                    "category": category,
                    "requirement_weight": requirement_weight,
                    "category_weight": category_weight,
                    "freq": freq,
                    "contribution": contribution,
                }
            )

        return {
            "target_node": job_node["node_id"],
            "total_score": total_score,
            "category_scores": category_scores,
            "requirement_matches": requirement_matches,
            "matched_requirements": [item["name"] for item in requirement_matches if item["freq"] == 1],
            "missing_requirements": [item["name"] for item in requirement_matches if item["freq"] == 0],
        }

    def evaluate_scores(self, cv_skills: List[str], requirement_groups: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Adapter for grouped requirements used by skill_based_matching."""
        job_node = {
            "node_id": "legacy_grouped_requirements",
            "requirements": [
                {
                    "name": requirement["name"],
                    "category": group["cluster"],
                    "weight": requirement["weight"],
                }
                for group in requirement_groups
                for requirement in group["skills"]
            ],
        }
        category_weights = {group["cluster"]: group["weight"] for group in requirement_groups}
        results = self.evaluate_node_scores(cv_skills, job_node, category_weights)
        return {
            "total_score": results["total_score"],
            "cluster_scores": results["category_scores"],
            "detailed_scores": results["requirement_matches"],
        }

    def process(
        self,
        cv_skills: List[str],
        job_node: Dict[str, Any],
        category_weights: Dict[str, float],
    ) -> Dict[str, Any]:
        logger.info("Evaluating CV against node {}", job_node["node_id"])
        return self.evaluate_node_scores(cv_skills, job_node, category_weights)


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("/", " ").replace("-", " ").split())


def f_match_mock(requirement: str, cv_skill: str) -> int:
    """Mock binary f_match. Real implementation can replace only this function."""
    req = normalize(requirement)
    skill = normalize(cv_skill)
    if req == skill or req in skill or skill in req:
        return 1

    synonym_groups = [
        {"sql", "database", "truy vấn"},
        {"python", "pandas", "numpy"},
        {"power bi", "tableau", "bi", "dashboard"},
        {"excel", "google sheets"},
        {"giao tiếp", "communication"},
        {"game mobile", "ứng dụng"},
        {"báo cáo", "phân tích"},
        {"tiếng anh", "english"},
    ]
    for terms in synonym_groups:
        if any(term in req for term in terms) and any(term in skill for term in terms):
            return 1
    return 0


def run_demo() -> None:
    evaluator = ResumeEvaluator()
    results = evaluator.process(SAMPLE_CV_SKILLS, SAMPLE_JOB_NODE, SAMPLE_CATEGORY_WEIGHTS)

    logger.info("Target node: {}", results["target_node"])
    logger.info("Score(Ru, vi): {}", results["total_score"])
    logger.info("Category scores: {}", results["category_scores"])
    logger.info("Matched requirements: {}", results["matched_requirements"])
    logger.info("Missing requirements: {}", results["missing_requirements"])


if __name__ == "__main__":
    run_demo()

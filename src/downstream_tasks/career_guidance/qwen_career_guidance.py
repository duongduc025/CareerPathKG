from __future__ import annotations

import json
import heapq
import math
import os
from typing import Any

import requests

try:
    from .data import SAMPLE_CURRENT_ROLE, SAMPLE_TARGET_ROLE, SAMPLE_TRANSITIONS
except ImportError:
    from data import SAMPLE_CURRENT_ROLE, SAMPLE_TARGET_ROLE, SAMPLE_TRANSITIONS

DEFAULT_MODEL_NAME = "qwen/Qwen2.5-14B-Instruct"
DEFAULT_TIMEOUT = 60


def encode_node(title: str, level: str) -> str:
    return f"{title}||{level}"


def decode_node(code: str) -> tuple[str, str]:
    title, level = code.split("||", maxsplit=1)
    return title, level


class CareerGraph:
    def __init__(self) -> None:
        self.graph: dict[str, dict[str, float]] = {}

    def add_edge(self, title_u: str, level_u: str, title_v: str, level_v: str, probability: float) -> None:
        source = encode_node(title_u, level_u)
        target = encode_node(title_v, level_v)
        self.graph.setdefault(source, {})[target] = probability

    def best_path(self, start_code: str, end_code: str) -> tuple[list[str] | None, float | None]:
        priority_queue: list[tuple[float, str, list[str]]] = [(0.0, start_code, [start_code])]
        visited: dict[str, float] = {}

        while priority_queue:
            cost, node, path = heapq.heappop(priority_queue)

            if node == end_code:
                return path, math.exp(-cost)

            if node in visited and visited[node] <= cost:
                continue
            visited[node] = cost

            for next_node, probability in self.graph.get(node, {}).items():
                if probability <= 0:
                    continue
                transition_cost = -math.log(probability)
                heapq.heappush(priority_queue, (cost + transition_cost, next_node, path + [next_node]))

        return None, None


def compute_skill_gap(current_requirements: list[str], target_requirements: list[str]) -> list[str]:
    return sorted(set(target_requirements) - set(current_requirements))


class QwenCareerGuidance:
    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("Thieu OpenRouter API key. Hay truyen api_key hoac dat bien moi truong OPENROUTER_API_KEY.")

        self.model_name = model_name
        self.timeout = timeout

    def call_qwen_guidance(self, skill_gap: list[str], best_path: list[str]) -> str:
        system_prompt = (
            "You are an experienced career advisor specializing in IT job transitions. "
            "Provide clear, structured, and actionable advice based on the skill gap "
            "and the recommended transition path."
        )
        user_prompt = f"""
Skill gap (missing requirements):
{json.dumps(skill_gap, indent=2, ensure_ascii=False)}

Recommended transition path:
{[decode_node(node) for node in best_path]}

Your tasks:
1. Explain why this transition path is reasonable.
2. Explain the missing skills and why they matter.
3. Recommend a structured learning plan and concrete next steps.
4. Give motivational and practical guidance for reaching the target role.
""".strip()

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
        }

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()

    def career_guidance_pipeline(
        self,
        graph: CareerGraph,
        current_title: str,
        current_level: str,
        target_title: str,
        target_level: str,
        current_requirements: list[str],
        target_requirements: list[str],
    ) -> dict[str, Any]:
        start_node = encode_node(current_title, current_level)
        target_node = encode_node(target_title, target_level)

        best_path, probability_score = graph.best_path(start_node, target_node)
        if best_path is None or probability_score is None:
            raise ValueError("No valid transition path found.")

        skill_gap = compute_skill_gap(current_requirements, target_requirements)
        guidance = self.call_qwen_guidance(skill_gap, best_path)

        return {
            "best_path": [decode_node(node) for node in best_path],
            "path_probability": probability_score,
            "skill_gap": skill_gap,
            "guidance": guidance,
        }


def build_demo_graph() -> CareerGraph:
    graph = CareerGraph()
    for title_u, level_u, title_v, level_v, probability in SAMPLE_TRANSITIONS:
        graph.add_edge(title_u, level_u, title_v, level_v, probability)
    return graph


def main() -> None:
    guidance_model = QwenCareerGuidance()
    graph = build_demo_graph()

    result = guidance_model.career_guidance_pipeline(
        graph=graph,
        current_title=str(SAMPLE_CURRENT_ROLE["title"]),
        current_level=str(SAMPLE_CURRENT_ROLE["level"]),
        target_title=str(SAMPLE_TARGET_ROLE["title"]),
        target_level=str(SAMPLE_TARGET_ROLE["level"]),
        current_requirements=list(SAMPLE_CURRENT_ROLE["requirements"]),
        target_requirements=list(SAMPLE_TARGET_ROLE["requirements"]),
    )

    print("\n--- Best Path ---")
    print(result["best_path"])
    print("\n--- Path Probability ---")
    print(result["path_probability"])
    print("\n--- Skill Gap ---")
    print(result["skill_gap"])
    print("\n--- AI Career Guidance ---")
    print(result["guidance"])


if __name__ == "__main__":
    main()

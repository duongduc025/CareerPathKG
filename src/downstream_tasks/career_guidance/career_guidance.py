from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

from data import SAMPLE_CURRENT_ROLE, SAMPLE_TARGET_ROLE, SAMPLE_TRANSITIONS
from loguru import logger


def encode_node(title: str, level: str) -> str:
    """Encode one career node as a stable string key."""
    return f"{title}||{level}"


def decode_node(code: str) -> Tuple[str, str]:
    """Decode one string key back to (title, level)."""
    title, level = code.split("||", maxsplit=1)
    return title, level


class CareerGraph:
    """Minimal directed weighted graph for career transitions.

    Each edge weight is a transition probability. The guidance task in the paper
    chooses the path whose probability product is maximal.
    """

    def __init__(self) -> None:
        self.graph: Dict[str, Dict[str, float]] = {}

    def add_edge(self, title_u: str, level_u: str, title_v: str, level_v: str, probability: float) -> None:
        source = encode_node(title_u, level_u)
        target = encode_node(title_v, level_v)
        self.graph.setdefault(source, {})[target] = probability

    def best_path(self, start_code: str, end_code: str) -> Tuple[Optional[List[str]], Optional[float]]:
        """Find the path with the highest transition-probability product.

        Paper objective:
            Q* = argmax product(w_ij)

        To make that searchable with Dijkstra-style logic, we convert each edge
        probability p into a cost -log(p). Then:

            maximize product(p)
            <=> minimize sum(-log(p))
        """

        priority_queue: List[Tuple[float, str, List[str]]] = [(0.0, start_code, [start_code])]
        visited: Dict[str, float] = {}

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


def compute_skill_gap(current_requirements: List[str], target_requirements: List[str]) -> List[str]:
    """Return requirements that exist in the target role but not the current role."""
    return sorted(set(target_requirements) - set(current_requirements))


def generate_mock_guidance(best_path: List[str], skill_gap: List[str]) -> str:
    """Create a small readable guidance summary from path and missing skills.

    This stands in for the paper's final LLM generation step. The point here is
    to show the structure of the output, not to imitate an actual model.
    """

    readable_path = " -> ".join(f"{title} ({level})" for title, level in map(decode_node, best_path))
    if skill_gap:
        return (
            f"Recommended path: {readable_path}. "
            f"Priority skills to build next: {', '.join(skill_gap)}."
        )
    return f"Recommended path: {readable_path}. No immediate skill gap was identified."


def build_demo_graph() -> CareerGraph:
    """Build a small mock graph from transition tuples."""
    graph = CareerGraph()
    for title_u, level_u, title_v, level_v, probability in SAMPLE_TRANSITIONS:
        graph.add_edge(title_u, level_u, title_v, level_v, probability)
    return graph


def career_guidance_pipeline(
    graph: CareerGraph,
    current_role: Dict[str, object],
    target_role: Dict[str, object],
) -> Dict[str, object]:
    """Run the career-guidance logic from path search to skill-gap analysis."""

    start_node = encode_node(str(current_role["title"]), str(current_role["level"]))
    target_node = encode_node(str(target_role["title"]), str(target_role["level"]))

    best_path, probability_score = graph.best_path(start_node, target_node)
    if best_path is None or probability_score is None:
        raise ValueError("Khong tim thay lo trinh chuyen viec hop le.")

    skill_gap = compute_skill_gap(
        list(current_role["requirements"]),
        list(target_role["requirements"]),
    )
    guidance = generate_mock_guidance(best_path, skill_gap)

    return {
        "best_path": [decode_node(node) for node in best_path],
        "path_probability": probability_score,
        "skill_gap": skill_gap,
        "guidance": guidance,
    }


def run_demo() -> None:
    graph = build_demo_graph()
    result = career_guidance_pipeline(
        graph=graph,
        current_role=SAMPLE_CURRENT_ROLE,
        target_role=SAMPLE_TARGET_ROLE,
    )

    logger.info("Best path: {}", result["best_path"])
    logger.info("Path probability: {:.4f}", result["path_probability"])
    logger.info("Skill gap: {}", result["skill_gap"])
    logger.info("Guidance: {}", result["guidance"])


if __name__ == "__main__":
    run_demo()

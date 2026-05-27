from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Sequence

from builder import build_edges, build_nodes
from extractor import extract_cv, extract_jd
from loguru import logger
from mock_data import RAW_CVS, RAW_JDS
from schema import CareerPathKG


def graph_to_dict(graph: CareerPathKG) -> Dict[str, object]:
    return {
        "nodes": {node_id: asdict(node) for node_id, node in graph.nodes.items()},
        "edges": [asdict(edge) for edge in graph.edges],
        "stats": {
            "num_nodes": len(graph.nodes),
            "num_edges": len(graph.edges),
            "avg_requirements_per_node": round(
                sum(len(node.requirements) for node in graph.nodes.values()) / max(len(graph.nodes), 1),
                2,
            ),
        },
    }


def export_graph_json(graph: CareerPathKG, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph_to_dict(graph), indent=2, ensure_ascii=False), encoding="utf-8")
    logger.success("Exported graph JSON to {}", path)


def print_graph_summary(graph: CareerPathKG) -> None:
    graph_dict = graph_to_dict(graph)
    stats = graph_dict["stats"]

    logger.success("Built mock CareerPathKG")
    logger.info("Nodes: {}", stats["num_nodes"])
    logger.info("Edges: {}", stats["num_edges"])
    logger.info("Avg requirements/node: {}", stats["avg_requirements_per_node"])

    logger.info("")
    logger.info("Nodes")
    for node_id, node in graph_dict["nodes"].items():
        logger.info("- {}", node_id)
        for req in node["requirements"]:
            logger.info("  - {:<24} category={:<22} weight={:.2f}", req["name"], req["category"], req["weight"])

    logger.info("")
    logger.info("Edges")
    for edge in graph_dict["edges"]:
        logger.info("- {} -> {} weight={:.2f} count={}", edge["source"], edge["target"], edge["weight"], edge["count"])


def construct_mock_career_path_kg(
    raw_cvs: Sequence[Dict[str, object]] = RAW_CVS,
    raw_jds: Sequence[Dict[str, object]] = RAW_JDS,
    output_path: str | Path | None = None,
) -> CareerPathKG:
    """Run the mock graph-construction pipeline from the paper.

    This is intentionally close to pseudocode: each block corresponds to one
    step in CareerPathKG construction, but the heavy NLP/model pieces are mocked.
    """

    # Step 1: Data acquisition.
    # In the real paper this means crawling CVs/JDs from recruitment platforms.
    # Here we start from small in-memory mock CV/JD records.
    logger.info("Step 1 | Data acquisition")
    logger.info("Loaded {} raw CVs and {} raw JDs", len(raw_cvs), len(raw_jds))

    # Step 2: Information parsing / extraction.
    # Real version: CV parser + JD parser + PII removal + title normalization.
    # Mock version: convert dictionaries into ParsedCV/ParsedJD dataclasses.
    logger.info("Step 2 | Extract CV/JD fields")
    parsed_cvs = [extract_cv(raw_cv) for raw_cv in raw_cvs]
    parsed_jds = [extract_jd(raw_jd) for raw_jd in raw_jds]
    logger.info("Parsed {} CVs and {} JDs", len(parsed_cvs), len(parsed_jds))

    # Step 3: Node construction.
    # Real version:
    #   JD requirements -> embedding -> clustering -> summarization -> LLM filtering
    #   -> category assignment -> requirement weighting from historical CVs.
    # Mock version:
    #   keyword canonicalization -> rule category -> f_match_mock-based weights.
    # Important:
    #   f_match_mock(requirement, cv_skill) lives in builder.py and plays the
    #   same role as the paper's transformer classifier f_match().
    logger.info("Step 3 | Construct career nodes")
    nodes = build_nodes(parsed_jds, parsed_cvs)
    logger.info("Constructed {} nodes", len(nodes))

    # Step 4: Edge construction.
    # Real version: map chronological work experiences to graph nodes, then count
    # consecutive transitions and row-normalize outgoing transition frequencies.
    logger.info("Step 4 | Construct transition edges")
    edges = build_edges(parsed_cvs)
    logger.info("Constructed {} directed weighted edges", len(edges))

    # Step 5: Assemble the CareerPathKG.
    graph = CareerPathKG(nodes=nodes, edges=edges)
    logger.success("Step 5 | CareerPathKG assembled")

    if output_path is not None:
        export_graph_json(graph, output_path)

    return graph


if __name__ == "__main__":
    built_graph = construct_mock_career_path_kg()
    print_graph_summary(built_graph)

from __future__ import annotations

from typing import Any, Dict, List

from data import BETA, EPSILON, SAMPLE_CATEGORY_WEIGHTS, SAMPLE_CV, SAMPLE_JD_POSTINGS, SAMPLE_JOB_NODES, SAMPLE_RESUMES, TOP_K_NODES
from loguru import logger


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("/", " ").replace("-", " ").split())


def f_match(requirement_a: str, requirement_b: str) -> int:
    """Mock binary matcher used everywhere in this file.

    This stands in for f_match in the paper. It returns 1 when two skill or
    requirement expressions are considered equivalent enough, otherwise 0.
    """

    left = normalize(requirement_a)
    right = normalize(requirement_b)
    if left == right or left in right or right in left:
        return 1

    synonym_groups = [
        {"sql", "database"},
        {"python", "pandas", "numpy"},
        {"power bi", "tableau", "dashboard", "bi dashboarding"},
        {"excel", "google sheets", "spreadsheet tools"},
        {"presentation", "present insights clearly"},
        {"data reporting", "phan tich", "bao cao du lieu"},
        {"communication", "stakeholder communication"},
        {"game mobile", "domain knowledge"},
        {"airflow"},
        {"kafka"},
        {"data pipeline"},
    ]
    for terms in synonym_groups:
        if any(term in left for term in terms) and any(term in right for term in terms):
            return 1
    return 0


def score_node(cv_skills: List[str], job_node: Dict[str, Any], category_weights: Dict[str, float]) -> float:
    """Compute Score(Ru, vi) for one CV and one standardized job node."""

    total_score = 0.0
    for requirement in job_node["requirements"]:
        category_weight = category_weights.get(requirement["category"], 1.0)
        requirement_weight = requirement["weight"]
        freq = max(f_match(requirement["name"], skill) for skill in cv_skills)
        total_score += category_weight * requirement_weight * freq
    return total_score


def top_k_nodes_for_cv(
    cv_skills: List[str],
    job_nodes: List[Dict[str, Any]],
    category_weights: Dict[str, float],
    top_k: int,
) -> List[Dict[str, Any]]:
    """Retrieve the candidate's top-K most relevant standardized job nodes."""

    scored_nodes = []
    for node in job_nodes:
        scored_nodes.append(
            {
                "node_id": node["node_id"],
                "score": score_node(cv_skills, node, category_weights),
            }
        )
    return sorted(scored_nodes, key=lambda item: item["score"], reverse=True)[:top_k]


def matched_node_requirements(cv_skills: List[str], job_node: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build M_u^v: standardized node requirements already satisfied by the CV."""

    matched_requirements = []
    for requirement in job_node["requirements"]:
        if any(f_match(requirement["name"], skill) == 1 for skill in cv_skills):
            matched_requirements.append(requirement)
    return matched_requirements


def candidate_jds_for_cv(candidate_top_k_nodes: List[Dict[str, Any]], jd_postings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Retrieve JDs whose mapped job nodes belong to the candidate's top-K nodes."""

    top_node_ids = {item["node_id"] for item in candidate_top_k_nodes}
    return [jd for jd in jd_postings if jd["node_id"] in top_node_ids]


def jd_requirement_gate(job_node: Dict[str, Any], jd_posting: Dict[str, Any]) -> Dict[str, int]:
    """Compute g_p(r) for every standardized requirement r in the mapped node.

    g_p(r) = max_q f_match(q, r)
    It indicates whether the concrete JD explicitly requires the standardized
    requirement r.
    """

    gate: Dict[str, int] = {}
    for requirement in job_node["requirements"]:
        requirement_name = requirement["name"]
        gate[requirement_name] = max(f_match(jd_requirement["name"], requirement_name) for jd_requirement in jd_posting["requirements"])
    return gate


def score_kg(
    matched_requirements: List[Dict[str, Any]],
    job_node: Dict[str, Any],
    jd_posting: Dict[str, Any],
    category_weights: Dict[str, float],
) -> float:
    """Compute the KG-based JD score from standardized requirement coverage."""

    gate = jd_requirement_gate(job_node, jd_posting)

    numerator = 0.0
    for requirement in matched_requirements:
        category_weight = category_weights.get(requirement["category"], 1.0)
        numerator += category_weight * requirement["weight"] * gate[requirement["name"]]

    denominator = 0.0
    for requirement in job_node["requirements"]:
        category_weight = category_weights.get(requirement["category"], 1.0)
        denominator += category_weight * requirement["weight"] * gate[requirement["name"]]

    return numerator / (denominator + EPSILON)


def out_of_node_requirements(job_node: Dict[str, Any], jd_posting: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build Q_out: JD requirements not captured by the mapped standardized node."""

    out_requirements = []
    for jd_requirement in jd_posting["requirements"]:
        is_captured = max(f_match(jd_requirement["name"], requirement["name"]) for requirement in job_node["requirements"])
        if is_captured == 0:
            out_requirements.append(jd_requirement)
    return out_requirements


def bonus_out(
    cv_skills: List[str],
    jd_posting: Dict[str, Any],
    job_node: Dict[str, Any],
    category_weights: Dict[str, float],
) -> float:
    """Compute the bonus for JD-specific requirements outside the node."""

    out_requirements = out_of_node_requirements(job_node, jd_posting)

    numerator = 0.0
    for requirement in out_requirements:
        category_weight = category_weights.get(requirement["category"], 1.0)
        numerator += category_weight * max(f_match(requirement["name"], skill) for skill in cv_skills)

    denominator = 0.0
    for requirement in jd_posting["requirements"]:
        category_weight = category_weights.get(requirement["category"], 1.0)
        denominator += category_weight

    return numerator / (denominator + EPSILON)


def score_jd(
    cv_skills: List[str],
    job_node: Dict[str, Any],
    jd_posting: Dict[str, Any],
    category_weights: Dict[str, float],
    beta: float,
) -> Dict[str, Any]:
    """Compute Score_JD(u, p) = Score_KG(u, p) + beta * Bonus_out(u, p)."""

    matched_requirements = matched_node_requirements(cv_skills, job_node)
    kg_score = score_kg(matched_requirements, job_node, jd_posting, category_weights)
    out_bonus = bonus_out(cv_skills, jd_posting, job_node, category_weights)
    final_score = kg_score + beta * out_bonus

    return {
        "jd_id": jd_posting["jd_id"],
        "node_id": jd_posting["node_id"],
        "score_kg": kg_score,
        "bonus_out": out_bonus,
        "score_jd": final_score,
    }


def rank_jds_for_cv(
    cv_skills: List[str],
    job_nodes: List[Dict[str, Any]],
    jd_postings: List[Dict[str, Any]],
    category_weights: Dict[str, float],
    top_k: int,
    beta: float,
) -> Dict[str, Any]:
    """Full CV-JD matching pipeline from node retrieval to JD reranking."""

    top_nodes = top_k_nodes_for_cv(cv_skills, job_nodes, category_weights, top_k=top_k)
    candidate_jds = candidate_jds_for_cv(top_nodes, jd_postings)
    node_index = {node["node_id"]: node for node in job_nodes}

    jd_scores = []
    for jd_posting in candidate_jds:
        jd_scores.append(
            score_jd(
                cv_skills=cv_skills,
                job_node=node_index[jd_posting["node_id"]],
                jd_posting=jd_posting,
                category_weights=category_weights,
                beta=beta,
            )
        )

    return {
        "top_nodes": top_nodes,
        "candidate_jds": candidate_jds,
        "ranked_jds": sorted(jd_scores, key=lambda item: item["score_jd"], reverse=True),
    }


def rank_resumes_for_jd(
    resumes: List[Dict[str, Any]],
    jd_posting: Dict[str, Any],
    job_nodes: List[Dict[str, Any]],
    category_weights: Dict[str, float],
    beta: float,
) -> List[Dict[str, Any]]:
    """Rank multiple CVs for one JD using the same JD-level score."""

    node_index = {node["node_id"]: node for node in job_nodes}
    job_node = node_index[jd_posting["node_id"]]

    ranking = []
    for resume in resumes:
        jd_score = score_jd(
            cv_skills=resume["skills"],
            job_node=job_node,
            jd_posting=jd_posting,
            category_weights=category_weights,
            beta=beta,
        )
        ranking.append(
            {
                "candidate_id": resume["candidate_id"],
                "score_jd": jd_score["score_jd"],
            }
        )
    return sorted(ranking, key=lambda item: item["score_jd"], reverse=True)


def run_demo() -> None:
    pipeline_result = rank_jds_for_cv(
        cv_skills=SAMPLE_CV["skills"],
        job_nodes=SAMPLE_JOB_NODES,
        jd_postings=SAMPLE_JD_POSTINGS,
        category_weights=SAMPLE_CATEGORY_WEIGHTS,
        top_k=TOP_K_NODES,
        beta=BETA,
    )

    logger.info("Top-K nodes for candidate {}", SAMPLE_CV["candidate_id"])
    for index, node in enumerate(pipeline_result["top_nodes"], start=1):
        logger.info("{}. {} | node_score={:.4f}", index, node["node_id"], node["score"])

    logger.info("")
    logger.info("Ranked JDs for candidate {}", SAMPLE_CV["candidate_id"])
    for index, jd in enumerate(pipeline_result["ranked_jds"], start=1):
        logger.info(
            "{}. {} | node={} | score_kg={:.4f} | bonus_out={:.4f} | score_jd={:.4f}",
            index,
            jd["jd_id"],
            jd["node_id"],
            jd["score_kg"],
            jd["bonus_out"],
            jd["score_jd"],
        )

    logger.info("")
    logger.info("Rank sample resumes for one concrete JD")
    resume_ranking = rank_resumes_for_jd(
        resumes=SAMPLE_RESUMES,
        jd_posting=SAMPLE_JD_POSTINGS[0],
        job_nodes=SAMPLE_JOB_NODES,
        category_weights=SAMPLE_CATEGORY_WEIGHTS,
        beta=BETA,
    )
    for index, item in enumerate(resume_ranking, start=1):
        logger.info("{}. {} | score_jd={:.4f}", index, item["candidate_id"], item["score_jd"])


if __name__ == "__main__":
    run_demo()

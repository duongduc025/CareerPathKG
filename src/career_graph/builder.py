from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from extractor import extract_cv, extract_jd
from mock_data import RAW_CVS, RAW_JDS
from schema import CareerEdge, CareerNode, CareerPathKG, ParsedCV, ParsedJD, Requirement, encode_node


CATEGORY_KEYWORDS = {
    "Tools & Technologies": {
        "airflow",
        "bi dashboarding",
        "deep learning framework",
        "docker",
        "excel",
        "git",
        "google sheets",
        "kubernetes",
        "mysql",
        "postgresql",
        "power bi",
        "python",
        "pytorch",
        "spark",
        "spreadsheet",
        "sql",
        "tableau",
        "tensorflow",
    },
    "Professional Skills": {
        "api",
        "architecture",
        "backend",
        "data pipeline",
        "machine learning",
        "optimization",
        "statistics",
        "system design",
    },
    "Soft Skills": {
        "collaborate",
        "communicate",
        "communication",
        "mentor",
        "presentation",
        "present",
        "teamwork",
    },
}

SYNONYMS = {
    "rest api": {"restful api", "api services", "backend api"},
    "sql": {"postgresql", "mysql", "database"},
    "docker": {"containerization", "containers"},
    "communication": {"communicate", "collaborate", "teamwork", "stakeholder communication"},
    "power bi": {"dashboard", "dashboards"},
    "data pipeline": {"data pipelines", "pipeline"},
    "deep learning framework": {"tensorflow", "pytorch"},
    "python": {"use python"},
    "spreadsheet tools": {"excel", "google sheets"},
}


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("/", " ").replace("-", " ").split())


def canonicalize_requirement(requirement: str) -> str:
    text = normalize(requirement)
    if "rest" in text and "api" in text:
        return "REST API"
    if "git" in text:
        return "Git"
    if "sql" in text or "postgresql" in text or "mysql" in text:
        return "SQL"
    if "docker" in text or "container" in text:
        return "Docker"
    if "kubernetes" in text:
        return "Kubernetes"
    if "airflow" in text:
        return "Apache Airflow"
    if "spark" in text:
        return "Apache Spark"
    if "power bi" in text or "tableau" in text or "dashboard" in text:
        return "BI dashboarding"
    if "excel" in text or "google sheets" in text:
        return "Spreadsheet tools"
    if "python" in text:
        return "Python"
    if "data pipeline" in text or "data pipelines" in text:
        return "Data pipeline"
    if "machine learning" in text:
        return "Machine learning"
    if "tensorflow" in text or "pytorch" in text:
        return "Deep learning framework"
    if "statistics" in text:
        return "Statistics"
    if "system design" in text or "architecture" in text:
        return "System design"
    if "mentor" in text:
        return "Mentoring"
    if "communicat" in text or "collaborat" in text or "teamwork" in text:
        return "Communication"
    if "present" in text:
        return "Presentation"
    return requirement.strip()


def categorize_requirement(requirement: str) -> str:
    text = normalize(requirement)
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return category
    return "Domain Experience"


def f_match_mock(requirement: str, skill: str) -> int:
    """Mock version of the paper's f_match(requirement, skill) classifier.

    In the real system, f_match is a transformer-based binary classifier:
        - input: one JD requirement and one CV skill
        - output: 1 if the skill satisfies the requirement, otherwise 0

    This mock keeps the same contract but replaces the model with simple rules:
        1. exact / substring match
        2. synonym-group match, e.g. "SQL" ~= "PostgreSQL"

    Keeping this function explicit is useful because the rest of graph
    construction depends on it when estimating requirement weights.
    """
    req = normalize(requirement)
    candidate = normalize(skill)

    # Rule 1: literal overlap. This catches simple pairs such as
    # "Python" vs "Use Python" or "REST API" vs "RESTful API".
    if req == candidate or req in candidate or candidate in req:
        return 1

    # Rule 2: semantic-ish overlap through a tiny hand-written synonym map.
    # This stands in for what PhoBERT/Transformer would learn in the real paper.
    for canonical, variants in SYNONYMS.items():
        terms = {canonical, *variants}
        req_hit = any(term in req for term in terms)
        skill_hit = any(term in candidate for term in terms)
        if req_hit and skill_hit:
            return 1
    return 0


def build_requirement_clusters(requirements: Iterable[str]) -> Dict[str, List[str]]:
    clusters: Dict[str, List[str]] = defaultdict(list)
    for requirement in requirements:
        clusters[canonicalize_requirement(requirement)].append(requirement)
    return dict(clusters)


def mapped_current_role(cv: ParsedCV) -> Tuple[str, str] | None:
    if not cv.experiences:
        return None
    latest = sorted(cv.experiences, key=lambda item: item.order)[-1]
    return latest.title, latest.level


def compute_requirement_weight(requirement: str, role_cvs: Sequence[ParsedCV]) -> float:
    """Estimate a requirement's node-level weight from historical CVs.

    This mirrors the paper's equation:

        weight(requirement) =
            count(CVs in this role where any skill satisfies requirement)
            / count(CVs in this role)

    The "satisfies" decision is delegated to f_match_mock().
    """
    if not role_cvs:
        return 0.0

    matched_count = 0
    for cv in role_cvs:
        # For each historical CV assigned to this role, check whether at least
        # one CV skill can satisfy the representative requirement.
        if any(f_match_mock(requirement, skill) for skill in cv.skills):
            matched_count += 1
    return matched_count / len(role_cvs)


def build_nodes(jds: Sequence[ParsedJD], cvs: Sequence[ParsedCV]) -> Dict[str, CareerNode]:
    """Build CareerPathKG nodes from parsed JDs and CVs.

    One node corresponds to one (job title, career level) pair.
    Each node stores representative requirements with category and weight.
    """
    nodes: Dict[str, CareerNode] = {}
    roles = sorted({(jd.title, jd.level) for jd in jds})

    for title, level in roles:
        role_jds = [jd for jd in jds if jd.title == title and jd.level == level]
        role_cvs = [cv for cv in cvs if mapped_current_role(cv) == (title, level)]
        raw_requirements = [req for jd in role_jds for req in jd.requirements]

        # Mock requirement clustering:
        #   real paper: embedding + agglomerative clustering + T5 summarization
        #   this demo: keyword canonicalization, e.g. "PostgreSQL" -> "SQL"
        clusters = build_requirement_clusters(raw_requirements)

        weighted_requirements = []
        for representative, examples in sorted(clusters.items()):
            # For every representative requirement, assign:
            #   - category: rule-based stand-in for LLM categorization
            #   - weight: empirical frequency from historical CVs using f_match_mock
            weighted_requirements.append(
                Requirement(
                    name=representative,
                    category=categorize_requirement(representative),
                    weight=compute_requirement_weight(representative, role_cvs),
                    examples=examples,
                )
            )

        node_id = encode_node(title, level)
        nodes[node_id] = CareerNode(
            node_id=node_id,
            title=title,
            level=level,
            requirements=weighted_requirements,
        )

    return nodes


def build_edges(cvs: Sequence[ParsedCV]) -> List[CareerEdge]:
    transition_counts: Counter[Tuple[str, str]] = Counter()
    outgoing_counts: Counter[str] = Counter()

    for cv in cvs:
        ordered_experiences = sorted(cv.experiences, key=lambda item: item.order)
        for current_exp, next_exp in zip(ordered_experiences, ordered_experiences[1:]):
            source = encode_node(current_exp.title, current_exp.level)
            target = encode_node(next_exp.title, next_exp.level)
            transition_counts[(source, target)] += 1
            outgoing_counts[source] += 1

    edges = []
    for (source, target), count in sorted(transition_counts.items()):
        edges.append(
            CareerEdge(
                source=source,
                target=target,
                count=count,
                weight=count / outgoing_counts[source],
            )
        )
    return edges


def build_mock_career_path_kg(
    raw_cvs: Sequence[Dict[str, object]] = RAW_CVS,
    raw_jds: Sequence[Dict[str, object]] = RAW_JDS,
) -> CareerPathKG:
    cvs = [extract_cv(raw_cv) for raw_cv in raw_cvs]
    jds = [extract_jd(raw_jd) for raw_jd in raw_jds]
    return CareerPathKG(nodes=build_nodes(jds, cvs), edges=build_edges(cvs))

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


def encode_node(title: str, level: str) -> str:
    return f"{title}||{level}"


@dataclass(frozen=True)
class Experience:
    title: str
    level: str
    order: int


@dataclass
class ParsedCV:
    candidate_id: str
    skills: List[str]
    experiences: List[Experience]


@dataclass
class ParsedJD:
    jd_id: str
    title: str
    level: str
    requirements: List[str]


@dataclass
class Requirement:
    name: str
    category: str
    weight: float
    examples: List[str] = field(default_factory=list)


@dataclass
class CareerNode:
    node_id: str
    title: str
    level: str
    requirements: List[Requirement]


@dataclass
class CareerEdge:
    source: str
    target: str
    weight: float
    count: int


@dataclass
class CareerPathKG:
    nodes: Dict[str, CareerNode]
    edges: List[CareerEdge]


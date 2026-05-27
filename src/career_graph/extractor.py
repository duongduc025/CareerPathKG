from __future__ import annotations

from typing import Dict, List

from schema import Experience, ParsedCV, ParsedJD


def split_skills(skill_text: str) -> List[str]:
    return [skill.strip() for skill in skill_text.split(",") if skill.strip()]


def extract_cv(raw_cv: Dict[str, object]) -> ParsedCV:
    """Mock extractor: converts already-structured CV text into parsed fields."""
    experiences = [
        Experience(title=str(item["title"]), level=str(item["level"]), order=index)
        for index, item in enumerate(raw_cv["experiences"])
    ]
    return ParsedCV(
        candidate_id=str(raw_cv["candidate_id"]),
        skills=split_skills(str(raw_cv["skills"])),
        experiences=experiences,
    )


def extract_jd(raw_jd: Dict[str, object]) -> ParsedJD:
    """Mock extractor: returns title, level, and requirement phrases from a JD."""
    return ParsedJD(
        jd_id=str(raw_jd["jd_id"]),
        title=str(raw_jd["title"]),
        level=str(raw_jd["level"]),
        requirements=[str(item) for item in raw_jd["requirements"]],
    )

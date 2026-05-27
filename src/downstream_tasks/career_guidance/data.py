"""Sample data for mock career guidance on top of the CareerPathKG."""

SAMPLE_CURRENT_ROLE = {
    "title": "Backend Engineer",
    "level": "Junior",
    "requirements": ["Python", "REST API", "Git", "Basic SQL"],
}


SAMPLE_TARGET_ROLE = {
    "title": "Backend Engineer",
    "level": "Lead",
    "requirements": ["Python", "REST API", "Git", "Advanced SQL", "System Design", "Leadership"],
}


SAMPLE_TRANSITIONS = [
    ("Backend Engineer", "Intern", "Backend Engineer", "Junior", 0.83),
    ("Backend Engineer", "Junior", "Backend Engineer", "Senior", 0.74),
    ("Backend Engineer", "Senior", "Backend Engineer", "Lead", 0.62),
    ("Backend Engineer", "Junior", "DevOps Engineer", "Junior", 0.22),
    ("DevOps Engineer", "Junior", "Platform Engineer", "Senior", 0.41),
    ("Platform Engineer", "Senior", "Backend Engineer", "Lead", 0.29),
]


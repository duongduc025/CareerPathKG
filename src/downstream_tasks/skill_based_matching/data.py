"""Sample data for CV-JD matching with node retrieval plus JD reranking."""

TOP_K_NODES = 2
BETA = 0.35
EPSILON = 1e-8


SAMPLE_CV = {
    "candidate_id": "candidate_001",
    "skills": [
        "Python",
        "SQL",
        "Power BI",
        "Tableau",
        "Excel",
        "Phan tich va bao cao du lieu",
        "Tieng Anh",
    ],
}


SAMPLE_CATEGORY_WEIGHTS = {
    "Professional Skills": 0.4,
    "Tools & Technologies": 0.3,
    "Soft Skills": 0.1,
    "Domain Experience": 0.2,
}


SAMPLE_JOB_NODES = [
    {
        "node_id": "Data Analyst||Junior",
        "title": "Data Analyst",
        "level": "Junior",
        "requirements": [
            {"name": "SQL", "category": "Tools & Technologies", "weight": 0.28},
            {"name": "Python", "category": "Tools & Technologies", "weight": 0.22},
            {"name": "BI dashboarding", "category": "Tools & Technologies", "weight": 0.18},
            {"name": "Spreadsheet tools", "category": "Tools & Technologies", "weight": 0.12},
            {"name": "Presentation", "category": "Soft Skills", "weight": 0.08},
            {"name": "Data reporting", "category": "Professional Skills", "weight": 0.12},
        ],
    },
    {
        "node_id": "Business Analyst||Junior",
        "title": "Business Analyst",
        "level": "Junior",
        "requirements": [
            {"name": "BRD documentation", "category": "Professional Skills", "weight": 0.30},
            {"name": "User story", "category": "Professional Skills", "weight": 0.25},
            {"name": "Stakeholder communication", "category": "Soft Skills", "weight": 0.20},
            {"name": "Presentation", "category": "Soft Skills", "weight": 0.15},
            {"name": "Spreadsheet tools", "category": "Tools & Technologies", "weight": 0.10},
        ],
    },
    {
        "node_id": "Data Engineer||Junior",
        "title": "Data Engineer",
        "level": "Junior",
        "requirements": [
            {"name": "Python", "category": "Tools & Technologies", "weight": 0.24},
            {"name": "SQL", "category": "Tools & Technologies", "weight": 0.24},
            {"name": "Data pipeline", "category": "Professional Skills", "weight": 0.22},
            {"name": "Airflow", "category": "Tools & Technologies", "weight": 0.18},
            {"name": "Communication", "category": "Soft Skills", "weight": 0.12},
        ],
    },
]


SAMPLE_JD_POSTINGS = [
    {
        "jd_id": "jd_data_analyst_001",
        "node_id": "Data Analyst||Junior",
        "requirements": [
            {"name": "SQL", "category": "Tools & Technologies"},
            {"name": "Power BI dashboard", "category": "Tools & Technologies"},
            {"name": "Excel", "category": "Tools & Technologies"},
            {"name": "Present insights clearly", "category": "Soft Skills"},
        ],
    },
    {
        "jd_id": "jd_data_analyst_002",
        "node_id": "Data Analyst||Junior",
        "requirements": [
            {"name": "SQL", "category": "Tools & Technologies"},
            {"name": "Tableau", "category": "Tools & Technologies"},
            {"name": "Data reporting", "category": "Professional Skills"},
            {"name": "Game mobile domain knowledge", "category": "Domain Experience"},
        ],
    },
    {
        "jd_id": "jd_business_analyst_001",
        "node_id": "Business Analyst||Junior",
        "requirements": [
            {"name": "BRD documentation", "category": "Professional Skills"},
            {"name": "User story", "category": "Professional Skills"},
            {"name": "Presentation", "category": "Soft Skills"},
        ],
    },
    {
        "jd_id": "jd_data_engineer_001",
        "node_id": "Data Engineer||Junior",
        "requirements": [
            {"name": "Python", "category": "Tools & Technologies"},
            {"name": "SQL", "category": "Tools & Technologies"},
            {"name": "Airflow", "category": "Tools & Technologies"},
            {"name": "Kafka", "category": "Tools & Technologies"},
            {"name": "Tableau", "category": "Tools & Technologies"},
        ],
    },
]


SAMPLE_RESUMES = [
    {
        "candidate_id": "candidate_001",
        "skills": ["Python", "SQL", "Excel", "Power BI", "Tableau"],
    },
    {
        "candidate_id": "candidate_002",
        "skills": ["BRD documentation", "User story", "Presentation"],
    },
]

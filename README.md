
## Overview
CPKG (Career Path Knowledge Graph) is an AI-powered system designed to match CVs with job descriptions through skill extraction, requirement summarization, and intelligent matching algorithms.
<img width="5376" height="3024" alt="cpkg4" src="https://github.com/user-attachments/assets/929da083-6b0c-4812-91bc-71dbef9cdb63" />

## Project Structure

```
CPKG/
├── src/
│   ├── req_skill_matching/
│   │   ├── train_match_model.py          # Training script for skill matching model
│   │   └── llm_matching_req_skill.py     # LLM-based requirement-skill matching
│   ├── jd_req_sum/
│   │   ├── train_sum_model.py            # Training script for summarization model
│   │   └── llm_req_sum.py                # LLM-based requirement summarization
│   └── downstream_tasks/
│       ├── skill_based_matching/         # Skill-based CV-JD matching
│       │   ├── data.py                   # Sample/mock matching data
│       │   └── matching.py               # Matching score, ranking logic, direct-file demo
│       ├── resume_evaluation/            # CV assessment against one CareerPathKG node
│       │   ├── data.py                   # Sample/mock CV and job-node data
│       │   └── evaluation.py             # Score(Ru, vi) evaluation logic
│       └── career_guidance/              # Career path guidance on the graph
│           ├── data.py                   # Sample/mock roles and transitions
│           └── career_guidance.py        # Path search, skill gap, and mock guidance
├── data/
│   ├── req_sum.jsonl                    # Job requirement summarization dataset
│   └── req_skill_matching.jsonl         # Skill-requirement matching dataset
└── README.md                             # This file
```

## Key Components

### 1. Requirement Skill Matching (`req_skill_matching/`)
Matches individual skills from CVs with job requirements using machine learning and LLM.

**Files:**
- `train_match_model.py`: Trains the skill matching model
- `llm_matching_req_skill.py`: Uses LLM for advanced matching

**Input Format (req_skill_matching.jsonl):**
```json
{"skill": "string", "req": "string", "label": 0/1}
```

### 2. Job Description Requirement Summarization (`jd_req_sum/`)
Summarizes and extracts key requirements from job descriptions.

**Files:**
- `train_sum_model.py`: Trains the summarization model
- `llm_req_sum.py`: Uses LLM for requirement extraction

### 3. Downstream Tasks (`downstream_tasks/`)

#### a) Skill-Based Matching (`skill_based_matching/`)
Matches CVs to job positions based on extracted skills.

- `data.py`: sample/mock CV and job data
- `matching.py`: score computation, ranking functions, and direct-file demo

#### b) Resume Evaluation (`resume_evaluation/`)
Scores and evaluates a CV against one CareerPathKG job node.

- `data.py`: sample/mock CV and job-node data
- `evaluation.py`: computes `Score(Ru, vi)` for one CV and one graph node

#### c) Career Guidance (`career_guidance/`)
Provides career path recommendations based on current and required skills.

- `data.py`: sample/mock current role, target role, and graph transitions
- `career_guidance.py`: best-path search, skill-gap analysis, and mock guidance text

## Data Format

### Requirement-Skill Matching Dataset
```jsonl
{
  "skill": "Java programming experience",
  "req": "Need backend developer proficient in Java",
  "label": 1
}
```

### Job Requirement Summarization Dataset
```jsonl
{
  "job_description": "full text of JD",
  "summary": "extracted key requirements"
}
```

## Usage

### Training Models
```bash
# Train skill matching model
python src/req_skill_matching/train_match_model.py

# Train summarization model
python src/jd_req_sum/train_sum_model.py
```

### Running Matching Tasks
```bash
# Skill-based matching
python src/downstream_tasks/skill_based_matching/matching.py

# Resume evaluation
python src/downstream_tasks/resume_evaluation/evaluation.py

# Career guidance
python src/downstream_tasks/career_guidance/career_guidance.py
```


## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## License

This project is licensed under the MIT License.

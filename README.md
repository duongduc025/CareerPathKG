# CareerPathKG

CareerPathKG is a research/demo project for building and using a career-path
knowledge graph. The repo contains:

- mock CareerPathKG construction from CV/JD records
- requirement summarization modules
- requirement-skill matching modules
- downstream demos for skill-based matching, resume evaluation, and career guidance
- a Streamlit viewer for the exported graph in `src/graph.json`

![CareerPathKG overview](https://github.com/user-attachments/assets/929da083-6b0c-4812-91bc-71dbef9cdb63)

## Project Structure

```text
CareerPathKG/
├── main.py
├── streamlit_app.py                    # Streamlit graph viewer
├── pyproject.toml                      # Python dependencies
├── uv.lock
├── paper/
│   └── EACL_2026_CareerpathKG.pdf
├── data/
│   ├── req_sum.jsonl                   # JD requirement summarization dataset
│   └── req_skill_matching.jsonl        # Requirement-skill matching dataset
└── src/
    ├── graph.json                      # Graph used by the Streamlit viewer
    ├── career_graph/                   # Mock CareerPathKG construction pipeline
    │   ├── builder.py
    │   ├── construction.py
    │   ├── extractor.py
    │   ├── mock_data.py
    │   └── schema.py
    ├── req_skill_matching/
    │   ├── PhoBERT_matching.py         # PhoBERT inference wrapper
    │   ├── XGBoost_matching.py         # TF-IDF + XGBoost inference wrapper
    │   ├── llm_matching_req_skill.py   # LLM-based matching
    │   ├── train_match_model.ipynb     # Training notebook
    │   └── tfidf-xgboost/              # Saved TF-IDF/XGBoost artifacts
    ├── jd_req_sum/
    │   ├── T5_req_sum.py               # T5 inference wrapper
    │   ├── gemini_3_flash_reqsum.py    # Gemini-based summarization
    │   ├── llm_req_sum.py              # LLM-based requirement summarization
    │   └── train_sum_model.ipynb       # Training notebook
    └── downstream_tasks/
        ├── skill_based_matching/
        ├── resume_evaluation/
        └── career_guidance/
```

## Installation

This project uses `pyproject.toml` and `uv.lock`.

```bash
uv sync
```

If you do not use `uv`, install the project dependencies from `pyproject.toml`
with your preferred Python package manager. Python `>=3.12` is required.

Some inference wrappers expect local model artifacts that are not fully included
in this repo:

- `src/req_skill_matching/PhoBERT_matching.py` expects a local `PhoBERT/` model directory.
- `src/jd_req_sum/T5_req_sum.py` expects a local `t5/` model directory.
- `src/req_skill_matching/XGBoost_matching.py` loads artifacts from `tfidf-xgboost/` and also requires the optional `xgboost` package.

## Usage

Run the placeholder project entrypoint:

```bash
uv run python main.py
```

Run the Streamlit graph viewer:

```bash
uv run streamlit run streamlit_app.py
```

Run the mock CareerPathKG construction pipeline:

```bash
cd src/career_graph
uv run python construction.py
```

Run downstream task demos:

```bash
uv run python src/downstream_tasks/skill_based_matching/matching.py
uv run python src/downstream_tasks/resume_evaluation/evaluation.py
uv run python src/downstream_tasks/career_guidance/career_guidance.py
```

Run model inference wrappers only after the required local artifacts are present:

```bash
uv run python src/req_skill_matching/PhoBERT_matching.py
uv run python src/req_skill_matching/XGBoost_matching.py
uv run python src/jd_req_sum/T5_req_sum.py
```

## Data Formats

Requirement-skill matching dataset:

```json
{"skill": "Java programming experience", "req": "Need backend developer proficient in Java", "label": 1}
```

Job requirement summarization dataset:

```json
{"job_description": "full text of JD", "summary": "extracted key requirements"}
```

## Main Components

### Career Graph Construction

`src/career_graph/` contains a mock implementation of the graph construction
flow from parsed CV/JD data. It builds career nodes, requirement clusters,
requirement weights, and directed transition edges.

### Requirement-Skill Matching

`src/req_skill_matching/` contains three matching approaches:

- `PhoBERT_matching.py`: loads a local transformer classifier
- `XGBoost_matching.py`: loads TF-IDF/XGBoost artifacts
- `llm_matching_req_skill.py`: LLM-based matching

Training work is kept in `train_match_model.ipynb`.

### Job Requirement Summarization

`src/jd_req_sum/` contains T5 and LLM/Gemini-based requirement summarization
modules. Training work is kept in `train_sum_model.ipynb`.

### Downstream Tasks

`src/downstream_tasks/` contains runnable mock demos for:

- skill-based CV-JD matching
- resume evaluation against one CareerPathKG node
- career path guidance using weighted graph transitions and skill-gap analysis

## License

This project is licensed under the MIT License.

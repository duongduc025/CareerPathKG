from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_GRAPH_PATH = ROOT_DIR / "src" / "graph.json"
LEVEL_ORDER = ["Intern", "Junior", "Middle", "Senior"]
LEVEL_COLORS = {
    "Intern": "#7fc97f",
    "Junior": "#4f8fd9",
    "Middle": "#f2b84b",
    "Senior": "#d85c5c",
}
SKILL_COLORS = {
    "competency": "#8f7bd8",
    "domain": "#36a99a",
    "tool": "#9f8f75",
    "default": "#8aa0b8",
}


@st.cache_data
def load_graph(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def default_families(families: list[str]) -> list[str]:
    preferred = [
        "Data Analyst",
        "Data Engineer",
        "Data Scientist",
        "Machine Learning Engineer",
        "AI Engineer",
    ]
    selected = [family for family in preferred if family in families]
    return selected or families[:6]


def sort_levels(levels: set[str]) -> list[str]:
    known = [level for level in LEVEL_ORDER if level in levels]
    other = sorted(level for level in levels if level not in LEVEL_ORDER)
    return known + other


def make_network_html(
    anchors: list[dict[str, Any]],
    skills: list[dict[str, Any]],
    anchor_edges: list[dict[str, Any]],
    skill_edges: list[dict[str, Any]],
) -> str:
    nodes = []
    for anchor in anchors:
        level = anchor.get("level", "")
        nodes.append(
            {
                "id": f"anchor_{anchor['id']}",
                "label": anchor["name"],
                "title": f"{anchor['family']}<br>{level}",
                "group": level,
                "shape": "box",
                "color": LEVEL_COLORS.get(level, "#7d93aa"),
                "font": {"color": "#17202a", "size": 17, "face": "Inter"},
                "margin": 10,
            }
        )

    for skill in skills:
        skill_type = skill.get("type", "default")
        nodes.append(
            {
                "id": f"skill_{skill['id']}",
                "label": skill["label"],
                "title": (
                    f"{skill['label']}<br>"
                    f"type: {skill_type}<br>"
                    f"avg weight: {skill.get('avg_weight', 0):.2f}<br>"
                    f"cluster size: {skill.get('cluster_size', 0)}"
                ),
                "group": f"skill_{skill_type}",
                "shape": "dot",
                "size": 8 + min(float(skill.get("avg_weight", 0)) * 24, 18),
                "color": SKILL_COLORS.get(skill_type, SKILL_COLORS["default"]),
                "font": {"color": "#27313c", "size": 13, "face": "Inter"},
            }
        )

    edges = []
    for edge in anchor_edges:
        width = 1 + float(edge.get("weight", 0)) * 5
        edges.append(
            {
                "from": f"anchor_{edge['source_id']}",
                "to": f"anchor_{edge['target_id']}",
                "label": f"{edge.get('weight', 0):.2f}",
                "title": (
                    f"{edge.get('source_name', edge['source_id'])} -> "
                    f"{edge.get('target_name', edge['target_id'])}<br>"
                    f"weight: {edge.get('weight', 0):.2f}"
                ),
                "arrows": "to",
                "color": {"color": "#586476", "highlight": "#1e6bff"},
                "width": width,
                "smooth": {"type": "dynamic"},
            }
        )

    for edge in skill_edges:
        width = 0.5 + float(edge.get("weight", 0)) * 4
        edges.append(
            {
                "from": f"anchor_{edge['source_id']}",
                "to": f"skill_{edge['target_id']}",
                "title": f"weight: {edge.get('weight', 0):.2f}",
                "color": {"color": "rgba(126, 140, 160, 0.42)", "highlight": "#1e6bff"},
                "width": width,
                "dashes": True,
            }
        )

    return f"""
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8" />
        <script src="https://unpkg.com/vis-network@9.1.9/dist/vis-network.min.js"></script>
        <style>
          html, body, #network {{
            width: 100%;
            height: 760px;
            margin: 0;
            background: #f7f8fb;
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          }}
          #network {{
            border: 1px solid #dce2ea;
            border-radius: 8px;
          }}
        </style>
      </head>
      <body>
        <div id="network"></div>
        <script>
          const nodes = new vis.DataSet({json.dumps(nodes, ensure_ascii=False)});
          const edges = new vis.DataSet({json.dumps(edges, ensure_ascii=False)});
          const container = document.getElementById("network");
          const data = {{ nodes, edges }};
          const options = {{
            interaction: {{
              hover: true,
              tooltipDelay: 120,
              navigationButtons: true,
              keyboard: true
            }},
            physics: {{
              enabled: true,
              solver: "forceAtlas2Based",
              forceAtlas2Based: {{
                gravitationalConstant: -75,
                centralGravity: 0.012,
                springLength: 150,
                springConstant: 0.05
              }},
              stabilization: {{ iterations: 180 }}
            }},
            layout: {{ improvedLayout: true }},
            nodes: {{
              borderWidth: 1,
              shadow: {{ enabled: true, size: 4, x: 1, y: 2 }}
            }},
            edges: {{
              font: {{ size: 11, align: "middle", strokeWidth: 3, strokeColor: "#f7f8fb" }},
              selectionWidth: 2
            }}
          }};
          const network = new vis.Network(container, data, options);
          network.once("stabilizationIterationsDone", () => {{
            network.setOptions({{ physics: false }});
            network.fit({{ animation: {{ duration: 450, easingFunction: "easeInOutQuad" }} }});
          }});
        </script>
      </body>
    </html>
    """


def top_skill_edges(
    edges: list[dict[str, Any]],
    visible_anchor_ids: set[int],
    min_weight: float,
    limit_per_anchor: int,
) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        if edge["source_id"] in visible_anchor_ids and float(edge.get("weight", 0)) >= min_weight:
            grouped[edge["source_id"]].append(edge)

    selected = []
    for anchor_id, anchor_edges in grouped.items():
        selected.extend(
            sorted(anchor_edges, key=lambda item: float(item.get("weight", 0)), reverse=True)[
                :limit_per_anchor
            ]
        )
    return selected


def render_node_details(
    selected_anchor_id: int,
    anchor_index: dict[int, dict[str, Any]],
    skill_index: dict[int, dict[str, Any]],
    anchor_edges: list[dict[str, Any]],
    skill_edges: list[dict[str, Any]],
) -> None:
    anchor = anchor_index[selected_anchor_id]
    st.subheader(anchor["name"])
    st.caption(f"Family: {anchor['family']} | Level: {anchor['level']}")

    outgoing = [
        edge
        for edge in anchor_edges
        if edge["source_id"] == selected_anchor_id and edge["target_id"] != selected_anchor_id
    ]
    incoming = [
        edge
        for edge in anchor_edges
        if edge["target_id"] == selected_anchor_id and edge["source_id"] != selected_anchor_id
    ]
    skills = [edge for edge in skill_edges if edge["source_id"] == selected_anchor_id]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Outgoing career paths**")
        if outgoing:
            st.dataframe(
                pd.DataFrame(
                    {
                        "target": edge.get("target_name", edge["target_id"]),
                        "weight": edge.get("weight", 0),
                    }
                    for edge in sorted(outgoing, key=lambda item: item.get("weight", 0), reverse=True)
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No outgoing career transition in the filtered graph.")

    with col2:
        st.markdown("**Incoming career paths**")
        if incoming:
            st.dataframe(
                pd.DataFrame(
                    {
                        "source": edge.get("source_name", edge["source_id"]),
                        "weight": edge.get("weight", 0),
                    }
                    for edge in sorted(incoming, key=lambda item: item.get("weight", 0), reverse=True)
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No incoming career transition in the filtered graph.")

    st.markdown("**Top linked skills**")
    if skills:
        st.dataframe(
            pd.DataFrame(
                {
                    "skill": skill_index[edge["target_id"]]["label"],
                    "type": skill_index[edge["target_id"]].get("type", ""),
                    "weight": edge.get("weight", 0),
                    "avg_weight": skill_index[edge["target_id"]].get("avg_weight", 0),
                }
                for edge in sorted(skills, key=lambda item: item.get("weight", 0), reverse=True)[:40]
                if edge["target_id"] in skill_index
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No linked skill is visible with the current filters.")


def main() -> None:
    st.set_page_config(page_title="CareerPathKG Graph Viewer", layout="wide")
    st.title("CareerPathKG Graph Viewer")

    graph_path = st.sidebar.text_input("Graph JSON path", str(DEFAULT_GRAPH_PATH))
    graph = load_graph(graph_path)

    anchors = graph["nodes"]["anchors"]
    skills = graph["nodes"]["skills"]
    anchor_to_anchor = graph["edges"]["anchor_to_anchor"]
    anchor_to_skill = graph["edges"]["anchor_to_skill"]

    families = sorted({anchor["family"] for anchor in anchors})
    levels = sort_levels({anchor["level"] for anchor in anchors})

    selected_families = st.sidebar.multiselect(
        "Role families",
        families,
        default=default_families(families),
    )
    selected_levels = st.sidebar.multiselect("Levels", levels, default=levels)
    min_transition_weight = st.sidebar.slider(
        "Min career transition weight",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
    )
    show_self_loops = st.sidebar.checkbox("Show self loops", value=False)
    show_skills = st.sidebar.checkbox("Show skill nodes", value=True)
    min_skill_weight = st.sidebar.slider(
        "Min skill edge weight",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01,
        disabled=not show_skills,
    )
    max_skills_per_role = st.sidebar.slider(
        "Max skills per role",
        min_value=1,
        max_value=40,
        value=8,
        disabled=not show_skills,
    )

    visible_anchors = [
        anchor
        for anchor in anchors
        if anchor["family"] in selected_families and anchor["level"] in selected_levels
    ]
    visible_anchor_ids = {anchor["id"] for anchor in visible_anchors}

    visible_anchor_edges = [
        edge
        for edge in anchor_to_anchor
        if edge["source_id"] in visible_anchor_ids
        and edge["target_id"] in visible_anchor_ids
        and float(edge.get("weight", 0)) >= min_transition_weight
        and (show_self_loops or edge["source_id"] != edge["target_id"])
    ]

    visible_skill_edges = (
        top_skill_edges(anchor_to_skill, visible_anchor_ids, min_skill_weight, max_skills_per_role)
        if show_skills
        else []
    )
    visible_skill_ids = {edge["target_id"] for edge in visible_skill_edges}
    visible_skills = [skill for skill in skills if skill["id"] in visible_skill_ids]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Roles", len(visible_anchors))
    metric_cols[1].metric("Skills", len(visible_skills))
    metric_cols[2].metric("Career edges", len(visible_anchor_edges))
    metric_cols[3].metric("Skill edges", len(visible_skill_edges))

    if not visible_anchors:
        st.warning("No role node matches the current filters.")
        return

    st.iframe(
        make_network_html(
            anchors=visible_anchors,
            skills=visible_skills,
            anchor_edges=visible_anchor_edges,
            skill_edges=visible_skill_edges,
        ),
        width="stretch",
        height=780,
    )

    anchor_index = {anchor["id"]: anchor for anchor in anchors}
    skill_index = {skill["id"]: skill for skill in skills}
    selected_anchor_name = st.selectbox(
        "Inspect role",
        [anchor["name"] for anchor in visible_anchors],
        index=0,
    )
    selected_anchor_id = next(
        anchor["id"] for anchor in visible_anchors if anchor["name"] == selected_anchor_name
    )
    render_node_details(
        selected_anchor_id=selected_anchor_id,
        anchor_index=anchor_index,
        skill_index=skill_index,
        anchor_edges=anchor_to_anchor,
        skill_edges=anchor_to_skill,
    )


if __name__ == "__main__":
    main()

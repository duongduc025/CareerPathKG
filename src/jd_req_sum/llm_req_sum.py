import argparse
import glob
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

SYSTEM_PROMPT = """
You are an expert in text analysis. Your task is to read a list of skill-related sentences belonging to the same cluster and summarize them into a single representative sentence, following these requirements:

- Produce an abstractive summary; do not copy any sentence verbatim.
- Select only one core skill that best represents the entire cluster.
- If there are synonymous expressions, keep only the most common phrasing.
- For software tools, always normalize the format to "using [tool]".
- Do not use parentheses, do not add explanations, and do not provide comments.
- Output must be a single concise line.

List of skills:
{skill_list}

Output format: one single concise summary line only.
"""

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = "qwen/qwen-14b-chat"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_DELAY_SECONDS = 2
DEFAULT_MAX_RETRIES = 3


@dataclass
class ReqSummaryConfig:
    results_folder: str
    output_folder: str
    api_keys: List[str]
    model: str = DEFAULT_MODEL
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    delay_between_requests_seconds: int = DEFAULT_DELAY_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES


class OpenRouterSummaryClient:
    def __init__(self, api_key: str, model: str, timeout_seconds: int) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def summarize(self, skills_list: List[str]) -> str:
        prompt = build_summary_prompt(skills_list)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )

        if response.status_code == 429:
            raise RuntimeError("rate_limit")
        if response.status_code in {401, 403}:
            raise PermissionError("unauthorized")
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return content.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-folder", required=True)
    parser.add_argument("--output-folder", required=True)
    parser.add_argument("--api-key", action="append", dest="api_keys", default=[])
    parser.add_argument("--api-keys-env", default="OPENROUTER_API_KEYS")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY_SECONDS)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


def load_api_keys(cli_keys: List[str], env_var_name: str) -> List[str]:
    keys = [key.strip() for key in cli_keys if key.strip()]
    env_value = os.getenv(env_var_name, "")
    if env_value:
        keys.extend(key.strip() for key in env_value.split(",") if key.strip())
    return keys


def build_config(args: argparse.Namespace) -> ReqSummaryConfig:
    api_keys = load_api_keys(args.api_keys, args.api_keys_env)
    if not api_keys:
        raise ValueError("Không có API key. Hãy truyền --api-key hoặc đặt biến môi trường tương ứng.")
    if not os.path.isdir(args.results_folder):
        raise ValueError(f"Results folder không tồn tại: {args.results_folder}")

    return ReqSummaryConfig(
        results_folder=args.results_folder,
        output_folder=args.output_folder,
        api_keys=api_keys,
        model=args.model,
        timeout_seconds=args.timeout,
        delay_between_requests_seconds=args.delay,
        max_retries=args.max_retries,
    )


def build_summary_prompt(skills_list: List[str]) -> str:
    formatted_skills = "\n".join(f'"{skill}",' for skill in skills_list)
    return SYSTEM_PROMPT.format(skill_list=formatted_skills)


def load_existing_output(output_path: str) -> Dict[str, Any]:
    if not os.path.exists(output_path):
        return {}

    with open(output_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_processed_ids(existing_output: Dict[str, Any]) -> set:
    processed_ids = set()
    for item in existing_output.get("skill_summaries", []):
        processed_ids.add(item["cluster_id"])
    return processed_ids


def initialize_output(base_name: str, clustering_data: Dict[str, Any], total_clusters: int) -> Dict[str, Any]:
    return {
        "metadata": {
            "source_file": base_name,
            "timestamp": clustering_data.get("metadata", {}).get("timestamp", ""),
            "total_clusters": total_clusters,
            "processing_timestamp": pd.Timestamp.now().isoformat(),
        },
        "skill_summaries": [],
    }


def request_summary_with_retry(
    client: OpenRouterSummaryClient,
    skills_list: List[str],
    key_index: int,
    max_retries: int,
) -> str:
    for attempt in range(max_retries):
        try:
            return client.summarize(skills_list)
        except RuntimeError as exc:
            if str(exc) != "rate_limit" or attempt == max_retries - 1:
                raise
            wait_time = (attempt + 1) * 15
            LOGGER.warning("API key #%s bị rate limit. Chờ %s giây rồi thử lại.", key_index + 1, wait_time)
            time.sleep(wait_time)

    raise RuntimeError("rate_limit")


def choose_key_index(start_index: int, key_count: int, exhausted_keys: set) -> Optional[int]:
    if len(exhausted_keys) == key_count:
        return None

    key_index = start_index % key_count
    while key_index in exhausted_keys:
        key_index = (key_index + 1) % key_count
    return key_index


def write_output(output_path: str, payload: Dict[str, Any]) -> None:
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def process_cluster(
    cluster: Dict[str, Any],
    existing_output: Dict[str, Any],
    config: ReqSummaryConfig,
    api_key: str,
    key_index: int,
) -> None:
    summary = request_summary_with_retry(
        OpenRouterSummaryClient(api_key, config.model, config.timeout_seconds),
        cluster["sentences"],
        key_index,
        config.max_retries,
    )
    existing_output["skill_summaries"].append(
        {
            "cluster_id": cluster["cluster_id"],
            "original_sentences_count": len(cluster["sentences"]),
            "original_sentences": cluster["sentences"],
            "skill_summary": summary,
            "processing_key": f"API_KEY_{key_index + 1}",
        }
    )
    LOGGER.info("Summary cluster %s: %s", cluster["cluster_id"], summary)


def process_result_file(
    result_file: str,
    config: ReqSummaryConfig,
    file_index: int,
    exhausted_keys: set,
) -> None:
    base_name = os.path.basename(result_file)
    output_name = base_name.replace("clustering_results_", "skill_summary_")
    output_path = os.path.join(config.output_folder, output_name)

    LOGGER.info("Đang xử lý file: %s", base_name)
    with open(result_file, "r", encoding="utf-8") as file:
        clustering_data = json.load(file)

    clusters = clustering_data.get("clusters", [])
    existing_output = load_existing_output(output_path)
    processed_ids = get_processed_ids(existing_output)
    if not existing_output:
        existing_output = initialize_output(base_name, clustering_data, len(clusters))

    remaining_clusters = [cluster for cluster in clusters if cluster["cluster_id"] not in processed_ids]
    LOGGER.info("Còn %s clusters chưa xử lý.", len(remaining_clusters))

    for cluster_index, cluster in enumerate(remaining_clusters):
        key_index = choose_key_index(cluster_index + file_index * 100, len(config.api_keys), exhausted_keys)
        if key_index is None:
            LOGGER.error("Tất cả API keys đã exhausted. Dừng xử lý.")
            return

        LOGGER.info("Cluster %s (%s sentences)", cluster["cluster_id"], len(cluster["sentences"]))
        try:
            process_cluster(cluster, existing_output, config, config.api_keys[key_index], key_index)
        except PermissionError:
            exhausted_keys.add(key_index)
            LOGGER.warning("API key #%s hết hạn hoặc không hợp lệ. Bỏ qua key này.", key_index + 1)
            continue
        except RuntimeError as exc:
            if str(exc) == "rate_limit":
                exhausted_keys.add(key_index)
                LOGGER.warning("API key #%s rate limit kéo dài. Bỏ qua key này.", key_index + 1)
                continue
            raise

        write_output(output_path, existing_output)
        time.sleep(config.delay_between_requests_seconds)

    LOGGER.info("Hoàn thành file: %s", base_name)


def process_clustering_results(config: ReqSummaryConfig) -> None:
    os.makedirs(config.output_folder, exist_ok=True)
    result_files = sorted(glob.glob(os.path.join(config.results_folder, "clustering_results_*.json")))
    if not result_files:
        raise FileNotFoundError("Không tìm thấy file clustering_results_*.json")

    LOGGER.info("Tìm thấy %s file để xử lý.", len(result_files))
    exhausted_keys: set = set()
    for file_index, result_file in enumerate(result_files):
        process_result_file(result_file, config, file_index, exhausted_keys)


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)
    try:
        config = build_config(args)
        process_clustering_results(config)
    except (FileNotFoundError, ValueError, requests.RequestException, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

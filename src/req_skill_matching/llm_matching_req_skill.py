import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import requests

SYSTEM_PROMPT = """
You are an expert in analyzing IT-related skills.
Your task is to compare a job requirement from a job description (jd_requirement) with a skill extracted from a resume (cv_skill), and classify their relationship into one of the following four labels:

0 – Disjoint:
The two items belong to different domains, share no meaningful overlap, and cannot substitute for each other in IT work.

1 – Related: Includes the following cases:
- Partial semantic overlap: the two items share some common ground (same domain, same purpose, or used in similar types of work) but neither fully contains the other.
- jd_requirement is a broad concept or domain, and cv_skill is a narrower subfield, subtype, or specific variant within it. Condition: everyone who has cv_skill is assumed to satisfy jd_requirement, but not vice versa.
- cv_skill is a broad concept or domain, and jd_requirement is a narrower subfield, subtype, or specific variant within it. Condition: everyone who satisfies jd_requirement is assumed to have cv_skill, but not vice versa.

Input: a list of 5 requirement–skill pairs:
- Pair 1: jd_requirement = "{jd_req_1}", cv_skill = "{cv_skill_1}"
- Pair 2: jd_requirement = "{jd_req_2}", cv_skill = "{cv_skill_2}"
- Pair 3: jd_requirement = "{jd_req_3}", cv_skill = "{cv_skill_3}"
- Pair 4: jd_requirement = "{jd_req_4}", cv_skill = "{cv_skill_4}"
- Pair 5: jd_requirement = "{jd_req_5}", cv_skill = "{cv_skill_5}"

Output requirement: return the result in JSON format:
{
  "pair_1": 0 or 1,
  "pair_2": 0 or 1,
  "pair_3": 0 or 1,
  "pair_4": 0 or 1,
  "pair_5": 0 or 1
}
"""

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = "qwen/qwen-2.5-14b-instruct"
DEFAULT_BATCH_SIZE = 5
DEFAULT_DELAY_SECONDS = 10
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_RETRIES = 3
REQUIRED_COLUMNS = ["jd_requirement", "cv_skill"]
QUOTA_ERROR_PATTERNS = [
    "429 You exceeded your current quota",
    "429 Resource has been exhausted",
    "Resource has been exhausted",
    "check quota",
    "quota",
]


@dataclass
class ReqSkillMatchingConfig:
    input_csv: str
    output_csv: str
    api_keys: List[str]
    model: str = DEFAULT_MODEL
    batch_size: int = DEFAULT_BATCH_SIZE
    delay_between_requests_seconds: int = DEFAULT_DELAY_SECONDS
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES


class OpenRouterMatcherClient:
    def __init__(self, api_key: str, model: str, timeout_seconds: int) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    def compare_pairs(self, skill_pairs: Sequence[Tuple[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": build_prompt(skill_pairs)}],
            "temperature": 0,
        }
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout_seconds,
        )
        if response.status_code == 429:
            raise RuntimeError("rate_limit")
        if response.status_code in {401, 403}:
            raise PermissionError("unauthorized")
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--api-key", action="append", dest="api_keys", default=[])
    parser.add_argument("--api-keys-env", default="OPENROUTER_API_KEYS")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY_SECONDS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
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


def build_config(args: argparse.Namespace) -> ReqSkillMatchingConfig:
    api_keys = load_api_keys(args.api_keys, args.api_keys_env)
    if not api_keys:
        raise ValueError("Không có API key. Hãy truyền --api-key hoặc đặt biến môi trường tương ứng.")
    if args.batch_size != DEFAULT_BATCH_SIZE:
        raise ValueError("Prompt hiện tại yêu cầu đúng 5 cặp mỗi batch. Hãy giữ --batch-size=5.")
    if not os.path.isfile(args.input_csv):
        raise ValueError(f"Không tìm thấy file input: {args.input_csv}")

    return ReqSkillMatchingConfig(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        api_keys=api_keys,
        model=args.model,
        batch_size=args.batch_size,
        delay_between_requests_seconds=args.delay,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
    )


def build_prompt(skill_pairs: Sequence[Tuple[str, str]]) -> str:
    padded_pairs = list(skill_pairs[:DEFAULT_BATCH_SIZE])
    while len(padded_pairs) < DEFAULT_BATCH_SIZE:
        padded_pairs.append(("", ""))

    return SYSTEM_PROMPT.format(
        jd_req_1=padded_pairs[0][0], cv_skill_1=padded_pairs[0][1],
        jd_req_2=padded_pairs[1][0], cv_skill_2=padded_pairs[1][1],
        jd_req_3=padded_pairs[2][0], cv_skill_3=padded_pairs[2][1],
        jd_req_4=padded_pairs[3][0], cv_skill_4=padded_pairs[3][1],
        jd_req_5=padded_pairs[4][0], cv_skill_5=padded_pairs[4][1],
    )


def is_quota_error(message: str) -> bool:
    return any(pattern in message for pattern in QUOTA_ERROR_PATTERNS)


def request_with_retry(
    client: OpenRouterMatcherClient,
    skill_pairs: Sequence[Tuple[str, str]],
    key_index: int,
    max_retries: int,
) -> str:
    for attempt in range(max_retries):
        try:
            response_text = client.compare_pairs(skill_pairs)
            if not is_quota_error(response_text):
                return response_text
            raise RuntimeError("rate_limit")
        except RuntimeError as exc:
            if str(exc) != "rate_limit" or attempt == max_retries - 1:
                raise
            wait_time = 60 * (attempt + 1)
            LOGGER.warning(
                "API key #%s gặp quota/rate limit. Chờ %s giây rồi thử lại.",
                key_index + 1,
                wait_time,
            )
            time.sleep(wait_time)

    raise RuntimeError("rate_limit")


def load_input_dataframe(input_csv: str) -> pd.DataFrame:
    dataframe = pd.read_csv(input_csv)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Thiếu các cột cần thiết: {missing_columns}")
    return dataframe


def load_existing_predictions(output_csv: str, dataframe: pd.DataFrame) -> pd.Series:
    if not os.path.exists(output_csv):
        return pd.Series(dtype="string")

    existing_df = pd.read_csv(output_csv)
    if len(existing_df) == len(dataframe) and "ai_prediction" in existing_df.columns:
        return existing_df["ai_prediction"].fillna("").astype("string")
    return pd.Series(dtype="string")


def extract_json_payload(raw_response: str) -> Dict[str, int]:
    if raw_response.startswith("ERROR:"):
        raise ValueError(raw_response)

    json_start = raw_response.find("{")
    json_end = raw_response.rfind("}") + 1
    if json_start == -1 or json_end <= json_start:
        raise ValueError(f"Invalid JSON format - {raw_response}")

    return json.loads(raw_response[json_start:json_end])


def apply_batch_result(dataframe: pd.DataFrame, batch_indices: List[int], raw_response: str) -> None:
    try:
        parsed_result = extract_json_payload(raw_response)
        for offset, row_index in enumerate(batch_indices, start=1):
            pair_key = f"pair_{offset}"
            dataframe.loc[row_index, "ai_prediction"] = str(parsed_result.get(pair_key, "ERROR: Missing result"))
    except (ValueError, json.JSONDecodeError) as exc:
        LOGGER.warning("Không parse được kết quả batch: %s", exc)
        for row_index in batch_indices:
            dataframe.loc[row_index, "ai_prediction"] = f"ERROR: {exc}"


def choose_key_index(start_index: int, key_count: int, exhausted_keys: set) -> int | None:
    if len(exhausted_keys) >= key_count:
        return None

    key_index = start_index % key_count
    attempts = 0
    while key_index in exhausted_keys and attempts < key_count:
        key_index = (key_index + 1) % key_count
        attempts += 1
    if attempts >= key_count:
        return None
    return key_index


def build_skill_pairs(dataframe: pd.DataFrame, batch_indices: List[int]) -> List[Tuple[str, str]]:
    return [
        (str(dataframe.loc[row_index, "jd_requirement"]), str(dataframe.loc[row_index, "cv_skill"]))
        for row_index in batch_indices
    ]


def process_skills_comparison(config: ReqSkillMatchingConfig) -> None:
    dataframe = load_input_dataframe(config.input_csv)
    dataframe["ai_prediction"] = load_existing_predictions(config.output_csv, dataframe)
    total_pairs = len(dataframe)
    exhausted_keys: set = set()

    remaining_pairs = (dataframe["ai_prediction"].isna() | (dataframe["ai_prediction"] == "")).sum()
    LOGGER.info("Đã đọc %s cặp kỹ năng từ %s", total_pairs, config.input_csv)
    LOGGER.info("Còn lại %s cặp chưa xử lý.", remaining_pairs)

    for batch_start in range(0, total_pairs, config.batch_size):
        batch_end = min(batch_start + config.batch_size, total_pairs)
        batch_indices = list(range(batch_start, batch_end))
        current_values = dataframe.loc[batch_indices, "ai_prediction"]
        if current_values.notna().all() and (current_values != "").all():
            LOGGER.info("Batch %s-%s đã được xử lý, bỏ qua.", batch_start + 1, batch_end)
            continue

        key_index = choose_key_index(batch_start // config.batch_size, len(config.api_keys), exhausted_keys)
        if key_index is None:
            LOGGER.error("Không còn API key khả dụng.")
            return

        skill_pairs = build_skill_pairs(dataframe, batch_indices)
        for offset, (jd_requirement, cv_skill) in enumerate(skill_pairs, start=batch_start + 1):
            LOGGER.info("Cặp %s: '%s' vs '%s'", offset, jd_requirement, cv_skill)

        try:
            raw_response = request_with_retry(
                OpenRouterMatcherClient(config.api_keys[key_index], config.model, config.timeout_seconds),
                skill_pairs,
                key_index,
                config.max_retries,
            )
        except PermissionError:
            exhausted_keys.add(key_index)
            LOGGER.warning("API key #%s hết hạn hoặc không hợp lệ. Chuyển sang key khác.", key_index + 1)
            continue
        except RuntimeError:
            exhausted_keys.add(key_index)
            LOGGER.warning("API key #%s hết quota/rate limit kéo dài. Chuyển sang key khác.", key_index + 1)
            continue
        except requests.RequestException as exc:
            raw_response = f"ERROR: {exc}"

        apply_batch_result(dataframe, batch_indices, raw_response)
        dataframe.to_csv(config.output_csv, index=False, encoding="utf-8-sig")
        LOGGER.info("Đã lưu kết quả vào %s", config.output_csv)

        if batch_end < total_pairs:
            LOGGER.info("Chờ %s giây trước batch tiếp theo.", config.delay_between_requests_seconds)
            time.sleep(config.delay_between_requests_seconds)


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)
    try:
        config = build_config(args)
        process_skills_comparison(config)
    except (ValueError, FileNotFoundError, pd.errors.EmptyDataError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

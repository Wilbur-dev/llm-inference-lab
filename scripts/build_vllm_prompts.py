#!/usr/bin/env python3
"""Build a fixed prompt set measured with the served model's tokenizer."""

import argparse
import json
from pathlib import Path
from typing import Any


SEEDS = [
    "工业革命改变了能源、生产组织、交通网络和城市生活。分析技术变化时，需要同时考虑资本、劳动与市场。",
    "大语言模型推理包括请求排队、prefill、decode 和流式返回。并发增加会影响首 token 延迟和整体吞吐。",
    "可靠的性能实验必须固定模型、采样参数和请求集合，同时保留逐请求原始数据、环境信息与失败记录。",
]


def chat_token_count(tokenizer: Any, prompt: str) -> int:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
    else:
        token_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    return len(token_ids)


def fit_prompt(tokenizer: Any, target: int, seed: str) -> tuple[str, int]:
    instruction = "阅读材料后概括其中的主要关系，并给出结构清晰的回答。材料："
    source = (seed + "\n") * max(target * 3, 1)
    low, high = 0, len(source)
    while low < high:
        middle = (low + high + 1) // 2
        count = chat_token_count(tokenizer, instruction + source[:middle])
        if count <= target:
            low = middle
        else:
            high = middle - 1
    candidates = range(max(0, low - 24), min(len(source), low + 24) + 1)
    best = min(
        candidates,
        key=lambda length: abs(
            chat_token_count(tokenizer, instruction + source[:length]) - target
        ),
    )
    prompt = instruction + source[:best]
    return prompt, chat_token_count(tokenizer, prompt)


def build_prompts(tokenizer: Any, targets: list[int]) -> list[dict[str, Any]]:
    records = []
    for target in targets:
        for index, seed in enumerate(SEEDS, 1):
            prompt, actual = fit_prompt(tokenizer, target, seed)
            records.append(
                {
                    "schema_version": "1",
                    "prompt_id": f"in{target}_{index:02d}",
                    "target_prompt_tokens": target,
                    "measured_prompt_tokens": actual,
                    "prompt": prompt,
                }
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--targets", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument(
        "--output", type=Path, default=Path("data/vllm/prompts_qwen2_5_1_5b.jsonl")
    )
    args = parser.parse_args()
    if any(target <= 0 for target in args.targets):
        parser.error("targets must be positive")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    records = build_prompts(tokenizer, args.targets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} prompts to {args.output}")
    for record in records:
        print(
            record["prompt_id"],
            record["target_prompt_tokens"],
            record["measured_prompt_tokens"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

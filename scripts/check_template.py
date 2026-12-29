"""Compare NVIDIA's chat template with chat_template.jinja. Runs without a GPU.

Each template writes the same tool call. The script then reads the call like NVIDIA's parser for
vLLM: json.loads on the text between the <TOOLCALL> tags, and no tool call after an error.

    uv run python scripts/check_template.py          # one call
    uv run python scripts/check_template.py --all    # every call of the training data
"""

import argparse
import json
import re

from datasets import load_dataset
from transformers import AutoTokenizer

from unsloth_demo.config import (
    CHAT_TEMPLATE_PATH,
    DATASET_NAME,
    DATASET_REVISION,
    MODEL_NAME,
    MODEL_REVISION,
)
from unsloth_demo.data import to_text

TOOLCALL = re.compile(r"<TOOLCALL>(.*?)</TOOLCALL>", re.DOTALL)

# The start of a training row, without its tool definitions.
ROW = {
    "system": "",
    "chat": (
        "USER: Can you tell me the latest news headlines for the United States?\n\n\n"
        'ASSISTANT: <functioncall> {"name": "get_news_headlines", '
        '"arguments": \'{"country": "United States"}\'} <|endoftext|>'
    ),
}


def read_calls(text: str) -> list[list | json.JSONDecodeError]:
    """Read every <TOOLCALL> in a rendered row: a list of calls, or the error of json.loads."""
    results = []
    for span in TOOLCALL.findall(text):
        try:
            results.append(json.loads(span))
        except json.JSONDecodeError as error:
            results.append(error)
    return results


def show_one_call(name: str, tokenizer) -> None:
    text = to_text(ROW, tokenizer)["text"]
    [result] = read_calls(text)
    print(f"{name} writes\n  {TOOLCALL.search(text)[0]}")
    if isinstance(result, json.JSONDecodeError):
        print(f"  The server finds no tool call: {result}\n")
    else:
        [call] = result
        print(f"  The server finds {call['name']}({json.dumps(call['arguments'])})\n")


def count_all_calls(name: str, tokenizer, rows) -> None:
    results = [result for row in rows for result in read_calls(to_text(row, tokenizer)["text"])]
    valid = sum(isinstance(result, list) for result in results)
    print(f"{name}: {valid:,} of {len(results):,} calls are valid JSON")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare NVIDIA's chat template with this one.")
    parser.add_argument(
        "--all", action="store_true", help="count every call of the training data (271 MB download)"
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    templates = {
        "NVIDIA's template": tokenizer.chat_template,
        "chat_template.jinja": CHAT_TEMPLATE_PATH.read_text(),
    }
    if args.all:
        rows = load_dataset(DATASET_NAME, revision=DATASET_REVISION, split="train")
    for name, template in templates.items():
        tokenizer.chat_template = template
        if args.all:
            count_all_calls(name, tokenizer, rows)
        else:
            show_one_call(name, tokenizer)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render any JSON template by replacing __PLACEHOLDER__ tokens.

Example:
    python configs/render_config.py \
        --template configs/qubo_config.json \
        --output experiments/example/qubo/qubo_config.resolved.json \
        --set EXPERIMENT_ID=example \
        --set N=256

Values are inserted as text before JSON validation. Therefore templates should
quote string placeholders and leave numeric/boolean/null placeholders unquoted.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PLACEHOLDER_PATTERN = re.compile(r"__([A-Z][A-Z0-9_]*)__")


def parse_assignment(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise argparse.ArgumentTypeError(
            f"Invalid --set value {item!r}; expected NAME=VALUE"
        )
    name, value = item.split("=", 1)
    name = name.strip()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise argparse.ArgumentTypeError(
            f"Invalid placeholder name {name!r}"
        )
    return name, value


def render(template: Path, output: Path, assignments: list[str]) -> None:
    text = template.read_text(encoding="utf-8")
    values = dict(parse_assignment(item) for item in assignments)

    required = set(PLACEHOLDER_PATTERN.findall(text))
    missing = sorted(required - set(values))
    if missing:
        raise ValueError(f"Missing placeholder values: {missing}")

    unused = sorted(set(values) - required)
    if unused:
        raise ValueError(f"Unused placeholder values: {unused}")

    for name, value in values.items():
        text = text.replace(f"__{name}__", value)

    unresolved = sorted(set(PLACEHOLDER_PATTERN.findall(text)))
    if unresolved:
        raise ValueError(f"Unresolved placeholders: {unresolved}")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Rendered template is not valid JSON: {exc}"
        ) from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(parsed, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Placeholder assignment; repeat for each value",
    )
    args = parser.parse_args()
    render(args.template, args.output, args.set)


if __name__ == "__main__":
    main()

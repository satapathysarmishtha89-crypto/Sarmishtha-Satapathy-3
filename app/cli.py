"""Interactive and single-query CLI for the Northstar Cloud Grounded Assistant."""

from __future__ import annotations

import argparse
import json
import sys

from app.assistant import GroundedAssistant
from app.config import AssistantConfig


def _print_response(resp_dict: dict[str, object], as_json: bool) -> None:
    if as_json:
        print(json.dumps(resp_dict, indent=2))
        return

    usage = resp_dict["usage"]
    assert isinstance(usage, dict)
    print(f"\n[{str(resp_dict['action']).upper()}] (confidence: {resp_dict['confidence']})")
    print(resp_dict["answer"])
    citations = resp_dict["citations"]
    if isinstance(citations, list) and citations:
        print(f"Citations: {', '.join(str(c) for c in citations)}")
    print(
        f"Tokens: {usage['input_tokens']} in / {usage['output_tokens']} out "
        f"({usage['total_tokens']} total) | Est. cost ({usage['model']}): "
        f"${usage['estimated_cost_usd']:.6f} | Latency: {resp_dict['latency_ms']} ms"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Northstar Cloud Grounded Assistant CLI")
    parser.add_argument("query", nargs="?", help="Single question to ask (omit for interactive mode)")
    parser.add_argument("--json", action="store_true", help="Print full JSON response payload")
    parser.add_argument("--model", help="Override reference pricing model (e.g. gpt-4o-mini, gpt-4o)")
    args = parser.parse_args(argv)

    base = AssistantConfig.from_env()
    config = (
        AssistantConfig(**{**base.__dict__, "model": args.model}) if args.model else base
    )
    assistant = GroundedAssistant(config)

    if args.query:
        resp = assistant.ask(args.query, session_id="cli-session")
        _print_response(resp.to_dict(), args.json)
        return 0

    print("Northstar Cloud Grounded Assistant (type 'exit' or 'quit' to stop)")
    print(f"Model pricing ref: {config.model} | Provider: {config.provider}")
    sid = "cli-interactive"
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            break
        resp = assistant.ask(q, session_id=sid)
        _print_response(resp.to_dict(), args.json)

    ledger = assistant.get_session(sid).to_dict()
    print(
        f"\nSession total: {ledger['turns']} turn(s), "
        f"{ledger['total_tokens']} tokens, ${ledger['total_cost_usd']:.6f} est. cost."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

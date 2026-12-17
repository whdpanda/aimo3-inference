"""Paired CPU screen of answer formatting on a local Qwen3 model."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

from aimo3.selection import extract_answer
from .dataset import read_labeled

PROMPTS = {
    "standard": r"Solve the problem. Put the final integer between 0 and 99999 in \boxed{}.",
    "concise": r"Solve the problem. Put the final integer between 0 and 99999 in \boxed{}. Limit the solution to 80 words.",
}
MODEL = "qwen3:8b"
OPTIONS = {
    "num_ctx": 2048,
    "num_predict": 256,
    "num_gpu": 0,
    "num_thread": 6,
    "seed": 42,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 20,
}


def request_local(port, route, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/{route}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=180) as response:
        return json.load(response)


def screen(path, output, port):
    rows, fingerprint = read_labeled(path)
    available = request_local(port, "tags")["models"]
    model = next((m for m in available if m["name"] == MODEL), None)
    if model is None:
        raise RuntimeError(f"Local model {MODEL} is required")
    manifest = {
        "model": MODEL,
        "digest": model["digest"],
        "ollama": request_local(port, "version")["version"],
        "dataset_sha256": fingerprint,
        "n": len(rows),
        "options": OPTIONS,
        "prompts": PROMPTS,
        "think": False,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        print(json.dumps(manifest, sort_keys=True), file=stream, flush=True)
        for i, row in enumerate(rows):
            # Alternate the order within pairs to distribute warm-cache effects.
            for condition in list(PROMPTS)[:: 1 if i % 2 == 0 else -1]:
                start = time.monotonic()
                result = request_local(
                    port,
                    "generate",
                    {
                        "model": MODEL,
                        "stream": False,
                        "think": False,
                        "system": PROMPTS[condition],
                        "prompt": row["problem"],
                        "options": OPTIONS,
                    },
                )
                answer = extract_answer(result["response"])
                observation = {
                    "row": i + 1,
                    "condition": condition,
                    "valid": answer is not None,
                    "correct": answer == row["answer"],
                    "stop": result.get("done_reason"),
                    "tokens": result["eval_count"],
                    "input_tokens": result["prompt_eval_count"],
                    "wall_s": round(time.monotonic() - start, 3),
                }
                print(json.dumps(observation, sort_keys=True), file=stream, flush=True)
                print(
                    i + 1,
                    condition,
                    observation["stop"],
                    observation["valid"],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    screen(args.csv, args.out, args.port)

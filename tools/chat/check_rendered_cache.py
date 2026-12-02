"""Verify rendered-prompt checkpoint reuse on a single-slot Qwen chat server."""

import argparse
import json
import urllib.request
import uuid


def complete(url, owner, prompt):
    body = dict(rendered_prompt=prompt, cache_session=owner, temperature=0, max_tokens=12)
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    pieces = []
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            if "t" in data:
                pieces.append(data["t"])
            if "cached_tokens" in data:
                return "".join(pieces), data
    raise RuntimeError("Missing completion statistics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8077/chat")
    args = parser.parse_args()
    owner = uuid.uuid4().hex
    prompt = ("<|im_start|>system\n" + "Read the following words carefully. " * 200
              + "<|im_end|>\n<|im_start|>user\nRepeat only: München."
              + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    answer, first = complete(args.url, owner, prompt)
    assert first["cached_tokens"] == 0
    extended = prompt + answer + "<|im_end|>\n<|im_start|>user\nAgain.<|im_end|>\n<|im_start|>assistant\n"
    warm, hit = complete(args.url, owner, extended)
    assert hit["cached_tokens"] > 0
    _, changed = complete(args.url, owner, extended.replace("Read", "Check", 1))
    assert changed["cached_tokens"] == 0
    other = uuid.uuid4().hex
    _, isolated = complete(args.url, other, extended.replace("Read", "Check", 1))
    assert isolated["cached_tokens"] == 0
    cold, baseline = complete(args.url, other, extended)
    assert warm == cold and warm
    assert hit["cached_tokens"] + hit["prefill_tokens"] == baseline["prefill_tokens"]
    print(f"Verified {hit['cached_tokens']} reused tokens, matching greedy output and isolated sessions.")


if __name__ == "__main__":
    main()

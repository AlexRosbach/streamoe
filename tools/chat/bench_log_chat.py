"""Reproduce the Mac log-reading benchmark. Uses synthetic text and Python's stdlib."""
import argparse
import json
import time
import urllib.request
import uuid


def log_prompt(rows, multi_marker=False):
    log = [
        f"row={i:05d} worker=import status=OK batch={i % 31:02d}"
        for i in range(1, rows + 1)
    ]
    if multi_marker:
        for index, worker, code in [(rows // 10, "archive", "PINE-18"),
                                    (rows // 2, "queue", "LIME-63"),
                                    (9 * rows // 10, "export", "ELM-29")]:
            log[index] = f"row={index+1:05d} worker={worker} status=ERROR code={code}"
        return "\n".join(["Read this synthetic log.", *log,
                          "List the three ERROR codes in file order. Use commas without spaces and no other text."])
    log[rows // 3] = f"row={rows // 3 + 1:05d} worker=import status=ERROR code=CEDAR-47"
    return "\n".join(["Read this synthetic log.", *log,
                      "Return only the code on the ERROR row."])


def complete(base, model, history, key, limit):
    body = dict(model=model, messages=history, temperature=0, stream=True, max_tokens=limit)
    if key:
        body["prompt_cache_key"] = key
    upstream = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    started = time.monotonic()
    first = None
    answer, usage, timings, finish = [], None, None, None
    with upstream.open(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event["choices"]:
                text = choice["delta"].get("content", "")
                if text:
                    if first is None:
                        first = time.monotonic()
                    answer.append(text)
                finish = choice.get("finish_reason") or finish
            if event.get("usage"):
                usage, timings = event["usage"], event["timings"]
    if first is None or usage is None or finish is None:
        raise RuntimeError("Incomplete response")
    return "".join(answer), dict(first_s=round(first-started, 3), total_s=round(time.monotonic()-started, 3),
                                 usage=usage, timings=timings, finish=finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8078/v1")
    parser.add_argument("--rows", type=int, default=180)
    parser.add_argument("--cold-control", action="store_true", help="Repeat the follow-up with a new key")
    parser.add_argument("--decode", action="store_true", help="Measure the same two generic writing prompts")
    parser.add_argument("--verify", action="store_true", help="Fail on a wrong answer or unexpected cache reuse")
    parser.add_argument("--multi-marker", action="store_true", help="Retrieve three errors at 10%, 50%, and 90%")
    parser.add_argument("--explain-worker", action="store_true", help="Measure a 48-token explanation on the same log")
    args = parser.parse_args()
    if args.rows < 3:
        parser.error("--rows must be at least 3")
    base = args.base.rstrip("/")
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(base + "/models", timeout=10) as r:
        model = json.load(r)["data"][0]["id"]
    if args.decode:
        for label, prompt in [
                ("explanation", "Explain how a refrigerator works in at least 150 words. Begin with the explanation."),
                ("story", "Write a short story in German about a clockmaker who misses the last train.")]:
            answer, result = complete(base, model, [{"role": "user", "content": prompt}], None, 48)
            print(json.dumps(dict(case=label, answer=answer, **result)), flush=True)
        return
    history = [{"role": "user", "content": log_prompt(args.rows, args.multi_marker)}]
    key = uuid.uuid4().hex
    for label in ["first", "follow-up"] + (["cold-control"] if args.cold_control else []):
        if label == "cold-control":
            key = uuid.uuid4().hex
        answer, result = complete(base, model, history, key, 24)
        expected = ("CEDAR-47" if label == "first" else "import")
        if args.multi_marker:
            expected = "PINE-18,LIME-63,ELM-29" if label == "first" else "queue"
        exact = answer.strip() == expected
        print(json.dumps(dict(case=label, rows=args.rows, answer=answer, expected=expected,
                              exact=exact, **result)), flush=True)
        cached = result["usage"]["prompt_tokens_details"]["cached_tokens"]
        if args.verify and (not exact or (label != "follow-up" and cached != 0)
                            or (label == "follow-up" and args.rows >= 40 and cached == 0)):
            raise SystemExit("Incorrect retrieval or checkpoint isolation")
        if label == "first":
            question = ("Which worker reported LIME-63? Return only the worker name." if args.multi_marker
                        else "Which worker reported the ERROR? Return only the worker name.")
            history += [{"role": "assistant", "content": answer}, {"role": "user", "content": question}]
        elif label == "follow-up" and args.explain_worker:
            question = ("Write a detailed explanation of why logging the name of the responsible worker "
                        "is useful. Use at least 120 words.")
            context = history + [{"role": "assistant", "content": answer}, {"role": "user", "content": question}]
            text, metrics = complete(base, model, context, key, 48)
            print(json.dumps(dict(case="explain-worker", rows=args.rows, answer=text, **metrics)), flush=True)
            if args.verify and (not text.strip() or (args.rows >= 40 and
                    metrics["usage"]["prompt_tokens_details"]["cached_tokens"] == 0)):
                raise SystemExit("Incomplete explanation or missed conversation checkpoint")


if __name__ == "__main__":
    main()

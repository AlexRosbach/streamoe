"""Compare two local OpenAI-compatible servers using identical synthetic requests."""

import argparse
import hashlib
import json
import re
import secrets
import sys
import time
import urllib.error
import urllib.request


def log_message(rows):
    workers = ("import", "queue", "export", "archive")
    lines = ["INFO " + workers[i % 4] + " ok" for i in range(rows)]
    codes = ["PINE-18", "LIME-63", "ELM-29"]
    for pos, code in zip((rows // 10, rows // 2, rows * 9 // 10), codes):
        lines[pos] = "ERROR code=" + code
    content = "\n".join(["Read the following synthetic service log.", *lines,
                         "List all three ERROR codes in file order. Return only the codes, separated by commas."])
    return content, ",".join(codes)


def request(args, messages, limit, stream=False, **options):
    body = dict(model=args.model, messages=messages, temperature=0, max_tokens=limit,
                stream=stream, **options)
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(args.base.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Prefer": "wait=0"})
    started = time.monotonic()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=args.timeout) as response:
        if not stream:
            data = json.load(response)
            choice = data["choices"][0]
            return choice["message"], {"finish": choice["finish_reason"], "usage": data["usage"],
                                       "total_s": round(time.monotonic() - started, 3)}
        first = None
        pieces = []
        finish = usage = timings = None
        done = False
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            for choice in chunk.get("choices", []):
                part = choice.get("delta", {}).get("content")
                if part:
                    if first is None:
                        first = time.monotonic()
                    pieces.append(part)
                finish = choice.get("finish_reason") or finish
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
    if not (done and first and usage and finish):
        raise RuntimeError("Incomplete streamed reply")
    return "".join(pieces), dict(first_s=round(first-started, 3),
                                 total_s=round(time.monotonic()-started, 3),
                                 finish=finish, usage=usage, timings=timings)


def test_tool(args):
    prompt = "Use lookup_batch to retrieve the receipt for batch WREN-42. Return only that receipt."
    tool = dict(type="function", function=dict(name="lookup_batch",
                description="Retrieve a synthetic batch receipt.",
                parameters=dict(type="object", properties={"batch": {"type": "string"}},
                                required=["batch"])))
    messages = [dict(role="user", content=prompt)]
    answer, first = request(args, messages, 128, tools=[tool], tool_choice="auto")
    calls = answer.get("tool_calls") or []
    if len(calls) != 1 or not calls[0].get("id") or first["finish"] != "tool_calls":
        raise ValueError(f"No valid tool call ({first})")
    call = calls[0]
    if call["function"]["name"] != "lookup_batch" or json.loads(call["function"]["arguments"]) != {"batch": "WREN-42"}:
        raise ValueError("Wrong tool name or arguments")
    receipt = "R-" + secrets.token_hex(4).upper()
    messages.extend([answer, dict(role="tool", tool_call_id=call["id"], content=json.dumps({"receipt":receipt}))])
    reply, second = request(args, messages, 48, stream=True, tools=[tool])
    received = re.search(r"(?<![A-Za-z0-9-])" + re.escape(receipt) + r"(?![A-Za-z0-9-])", reply) is not None
    return dict(ok=received and second["finish"] == "stop", exact_format=reply.strip() == receipt,
                expected=receipt, reply=reply, call=first, follow_up=second)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, help="Local server URL ending in /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--case", required=True, choices=["short", "tool", "log"])
    p.add_argument("--rows", type=int, default=16350)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    if args.rows < 10:
        p.error("use at least ten log rows")
    started = time.monotonic()
    result = dict(case=args.case, model=args.model)
    try:
        if args.case == "tool":
            result.update(test_tool(args))
        else:
            if args.case == "log":
                prompt, expected = log_message(args.rows)
                result.update(rows=args.rows, expected=expected)
                limit = 48
            else:
                prompt = "Explain how a refrigerator works in at least 150 words. Begin with the explanation."
                limit = 48
            result["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
            reply, metrics = request(args, [dict(role="user", content=prompt)], limit, stream=True)
            result.update(metrics, reply=reply, ok=bool(reply.strip()))
            if args.case == "log":
                result["ok"] = reply.replace(" ", "").strip() == expected and metrics["finish"] == "stop"
    except urllib.error.HTTPError as error:
        result.update(ok=False, http=error.code, error=error.read(2000).decode(errors="replace"))
    except Exception as error:
        result.update(ok=False, error=str(error))
    result["elapsed_s"] = round(time.monotonic()-started, 3)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

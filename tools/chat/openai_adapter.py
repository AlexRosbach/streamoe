import json
import os
import re
from pathlib import Path
from jinja2 import Environment
from jinja2.ext import Extension
import threading
import time
import urllib.request
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "qwen3.6-35b-a3b-4bit"
registry = os.environ.get("STREAMOE_MODEL_REGISTRY")
NATIVE = json.loads(Path(registry).read_text()) if registry else {}
ALIASES = [name.strip() for name in os.environ.get("STREAMOE_MODEL_ALIASES","").split(",") if name.strip()]
MODELS = tuple(dict.fromkeys([MODEL, *ALIASES, *NATIVE]))
ENGINE = os.environ.get("STREAMOE_ENGINE", "http://127.0.0.1:8077/chat")
CONTEXT = int(os.environ.get("STREAMOE_CONTEXT", "32768"))
ENGINE_TIMEOUT = int(os.environ.get("STREAMOE_ENGINE_TIMEOUT", "1200"))
LOCK = threading.Lock()
# Most clients use short deadlines. Slow clients can opt into a longer queue.
DEFAULT_QUEUE_WAIT = 180
MAX_QUEUE_WAIT = 900
# Only the most recent tool turn can still own the engine's single checkpoint.
# Protected by LOCK. Bind continuation to an opaque ID issued to this client.
LAST_CALLS = {}
env = Environment()
def template_error(message):
    raise ValueError(message)
env.globals["raise_exception"] = template_error
template_path = Path(os.environ.get("STREAMOE_TEMPLATE",
                     Path.home() / "models/qwen3-6-35b-a3b/mlx-4bit/chat_template.jinja"))
TEMPLATE = env.from_string(template_path.read_text(encoding="utf-8"))


class GenerationBlock(Extension):
    """Render the Transformers assistant-mask block when producing an inference prompt."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


model_env = Environment(extensions=[GenerationBlock], trim_blocks=True, lstrip_blocks=True)
model_env.globals["raise_exception"] = template_error
TEMPLATES = {name:model_env.from_string(Path(record["template"]).read_text(encoding="utf-8"))
             for name,record in NATIVE.items() if record.get("template")}
CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w.-]+)>\r?\n?(.*?)\r?\n?</parameter>", re.S)

def decode_calls(answer, tools):
    functions = {t["function"]["name"]: t["function"] for t in tools}
    calls = []
    for match in CALL.finditer(answer):
        name, params = match.groups()
        if name not in functions:
            raise ValueError("Model requested an unknown function.")
        schema = functions[name].get("parameters") or {}
        args = {}
        for arg in PARAM.finditer(params):
            key, raw = arg.groups()
            kind = schema.get("properties", {}).get(key, {}).get("type")
            if kind == "string":
                value = raw
            else:
                try:
                    value = json.loads(raw)
                except ValueError:
                    if kind:
                        raise ValueError("Model produced invalid function arguments.")
                    value = raw
            if key in args:
                raise ValueError("Model produced duplicate function arguments.")
            args[key] = value
        if PARAM.sub("", params).strip() or not set(schema.get("required", ())).issubset(args):
            raise ValueError("Model produced incomplete function arguments.")
        # Portable opaque ID: some clients strip punctuation before echoing it.
        calls.append({"id": uuid.uuid4().hex, "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}})
    content = CALL.sub("", answer).strip()
    if "<tool_call>" in content or "</tool_call>" in content:
        raise ValueError("Model produced an incomplete tool call.")
    return content, calls

UPSTREAM = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def response_schema(body):
    option = body.get("response_format")
    if option is None or option == {"type": "text"}:
        return None
    if not isinstance(option, dict):
        raise ValueError("Invalid response_format.")
    if option.get("type") == "json_object":
        return {"type": "object"}
    definition = option.get("json_schema")
    if option.get("type") != "json_schema" or not isinstance(definition, dict) or not isinstance(definition.get("schema"), dict):
        raise ValueError("Expected json_object or a JSON schema.")
    return definition["schema"]


def schema_validator(schema):
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
        from referencing import Registry
    except ImportError as exc:
        raise ValueError("JSON output requires the jsonschema package on the adapter.") from exc
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("Invalid JSON response schema.") from exc
    return Draft202012Validator(schema, registry=Registry())


def parse_request(body, schema=None):
    if not isinstance(body, dict) or body.get("model") not in MODELS:
        raise ValueError("Select an available model ID from GET /v1/models.")
    if body.get("n", 1) != 1:
        raise ValueError("This provider supports one response.")
    choice = body.get("tool_choice", "auto")
    if choice not in (None, "none", "auto", "required") and not isinstance(choice, dict):
        raise ValueError("Invalid tool_choice.")
    tools = body.get("tools") or []
    if not isinstance(tools, list) or not all(isinstance(t, dict) and t.get("type") == "function"
          and isinstance(t.get("function"), dict) and isinstance(t["function"].get("name"), str)
          for t in tools):
        raise ValueError("Only function tools are supported.")
    if isinstance(choice, dict):
        if not isinstance(choice.get("function"), dict):
            raise ValueError("Invalid named tool choice.")
        tools = [t for t in tools if t["function"]["name"] == choice["function"].get("name")]
    if choice == "none":
        tools = []
    required = choice == "required" or isinstance(choice, dict)
    if required and not tools:
        raise ValueError("No matching tool was supplied.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("A messages array is required.")
    history = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Invalid message.")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Unsupported message role.")
        content = message.get("content")
        if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") == "text"
            and isinstance(part.get("text"), str) for part in content
        ):
            content = "\n".join(part["text"] for part in content)
        if content is None and role == "assistant" and message.get("tool_calls"):
            content = ""
        if not isinstance(content, str):
            raise ValueError("Only text content is supported.")
        history.append({"role": "system" if role == "developer" else role, "content": content})
        if role == "tool" and isinstance(message.get("tool_call_id"), str):
            history[-1]["tool_call_id"] = message["tool_call_id"]
        if message.get("tool_calls"):
            if role != "assistant" or not isinstance(message["tool_calls"], list):
                raise ValueError("Invalid tool call history.")
            calls = []
            for call in message["tool_calls"]:
                try:
                    function = call["function"]
                    arguments = json.loads(function["arguments"])
                    if not isinstance(arguments, dict) or not isinstance(function["name"], str):
                        raise ValueError("Invalid function.")
                    parsed_call = {"function": {"name": function["name"], "arguments": arguments}}
                    if isinstance(call.get("id"), str):
                        parsed_call["id"] = call["id"]
                    calls.append(parsed_call)
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Invalid historical function call.")
            history[-1]["tool_calls"] = calls
    if history[-1]["role"] not in ("user", "tool"):
        raise ValueError("The last message must be from the user or a tool.")
    if schema is not None:
        instruction = (
            "The following JSON Schema defines the required answer format:\n"
            + json.dumps(schema, separators=(",", ":"))
            + "\nAnswer the user's question with a JSON instance. Fill its fields with the actual results. "
              "Do not repeat the schema or include Markdown."
        )
        if history[0]["role"] == "system":
            history[0]["content"] += "\n" + instruction
        else:
            history.insert(0, {"role": "system", "content": instruction})
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is None:
        max_tokens = 512
    context = NATIVE.get(body["model"], {}).get("context", CONTEXT)
    if type(max_tokens) is not int or not 1 <= max_tokens < context:
        raise ValueError(f"max_tokens must be between 1 and {context-1}.")
    request = {"max_tokens": max_tokens, "think": False}
    # A client opts in with an opaque conversation key. Exact token matching
    # and the single checkpoint are handled by the engine, including edits.
    cache_key = body.get("prompt_cache_key")
    if cache_key is not None and (not isinstance(cache_key, str) or not 1 <= len(cache_key) <= 96):
        raise ValueError("prompt_cache_key must be a string of 1 to 96 characters.")
    if body["model"] in TEMPLATES or cache_key or tools or any(m["role"] == "tool" or "tool_calls" in m for m in history):
        instruction = ""
        if body["model"] in TEMPLATES and tools:
            instruction = ("When a requested action or lookup needs an available tool, emit its XML tool call "
                           "and wait for the real tool result. Never simulate a tool response. "
                           "Answer directly when no tool is needed.")
        if required:
            instruction = (instruction + " You must call one of the supplied functions to answer this turn.").strip()
        if instruction:
            if history[0]["role"] == "system":
                history[0]["content"] += "\n" + instruction
            else:
                history.insert(0, {"role": "system", "content": instruction})
        request["rendered_prompt"] = TEMPLATES.get(body["model"], TEMPLATE).render(
            messages=history, tools=tools, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off",
        )
        if cache_key:
            request["cache_session"] = "conversation:" + cache_key
    else:
        request.update(message=history.pop()["content"], history=history)
    for field, maximum in (("temperature", 2), ("top_p", 1)):
        value = body.get(field)
        if value is not None:
            if type(value) not in (int, float) or not 0 <= value <= maximum:
                raise ValueError(f"Invalid {field}.")
            request[field] = value
    return request, tools, required


def queue_wait_seconds(preferences):
    for header in preferences:
        for preference in header.split(","):
            match = re.fullmatch(r"wait\s*=\s*([0-9]{1,9})", preference.strip(), re.I)
            if match:
                return min(int(match.group(1)), MAX_QUEUE_WAIT)
    return DEFAULT_QUEUE_WAIT


def activate_native(name):
    if not NATIVE:
        return
    target = name if name in NATIVE else MODEL
    info_url = urllib.parse.urljoin(ENGINE, "info")

    def active():
        with UPSTREAM.open(info_url, timeout=5) as response:
            return json.load(response)["info"].get("api_model")

    if active() == target:
        return
    change = urllib.request.Request(urllib.parse.urljoin(ENGINE, "model"), data=json.dumps(target).encode(),
                                    headers={"Content-Type":"application/json"})
    with UPSTREAM.open(change, timeout=180) as response:
        json.load(response)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            if active() == target:
                LAST_CALLS.clear()
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.35)
    raise OSError(f"Native model {target} did not become ready.")


def events(response):
    event = None
    for raw in response:
        line = raw.decode().strip()
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            yield event, json.loads(line[6:])
        elif not line:
            event = None
    raise OSError("StreamOE closed the connection before finishing.")


class Handler(BaseHTTPRequestHandler):
    def json_reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.json_reply(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}})

    def do_GET(self):
        path = self.path.rstrip("/")
        if path == "/v1/streamoe/status":
            try:
                with UPSTREAM.open(urllib.parse.urljoin(ENGINE, "info"), timeout=3) as response:
                    self.json_reply(200, json.load(response))
            except (OSError, ValueError):
                self.error(503, "Engine status is temporarily unavailable.")
        elif path == "/v1/models":
            self.json_reply(200, {"object": "list", "data": [
                {"id": name, "object": "model", "created": 0, "owned_by": "streamoe",
                 "context_length": NATIVE.get(name, {}).get("context", CONTEXT)} for name in MODELS
            ]})
        else:
            self.error(404, "Unknown endpoint.")

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self.error(404, "Unknown endpoint.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2 * 1024 * 1024:
                raise ValueError("Invalid request size.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON request object.")
            schema = response_schema(body)
            validator = schema_validator(schema) if schema is not None else None
            request, tools, required = parse_request(body, schema)
        except (ValueError, UnicodeError) as exc:
            return self.error(400, str(exc))

        wait_seconds = queue_wait_seconds(self.headers.get_all("Prefer", []))
        if not LOCK.acquire(timeout=wait_seconds):
            return self.error(503, "StreamOE is busy.")
        started = False
        streaming = body.get("stream") is True
        metadata = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": body["model"]}

        def emit(delta, finish=None):
            chunk = dict(metadata, object="chat.completion.chunk", choices=[
                {"index": 0, "delta": delta, "finish_reason": finish}
            ])
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.flush()

        try:
            activate_native(body["model"])
            if "rendered_prompt" in request and "cache_session" not in request:
                latest = next((msg for msg in reversed(body["messages"])
                               if msg.get("role") == "assistant"), {})
                key = next((LAST_CALLS[call["id"]] for call in latest.get("tool_calls") or []
                            if isinstance(call.get("id"), str) and call["id"] in LAST_CALLS), None)
                request["cache_session"] = key or uuid.uuid4().hex
            LAST_CALLS.clear()
            upstream = urllib.request.Request(
                ENGINE, data=json.dumps(request).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            timeout = NATIVE.get(body["model"], {}).get("timeout", ENGINE_TIMEOUT)
            with UPSTREAM.open(upstream, timeout=timeout) as response:
                pieces = []
                prefill_secs = None
                for event, data in events(response):
                    if event == "prefill":
                        prefill_secs = data.get("secs")
                    if event == "error":
                        raise ValueError(data["error"])
                    if streaming and not started and (event == "prefill" or "t" in data or event == "done"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        started = True
                        emit({"role": "assistant", "content": ""})
                    if "t" in data:
                        if streaming and not tools and validator is None:
                            emit({"content": data["t"]})
                        else:
                            pieces.append(data["t"])
                    if event == "done":
                        cached = data.get("cached_tokens", 0)
                        prompt = data["prefill_tokens"] + cached
                        tokens = data["tokens"]
                        usage = {"prompt_tokens": prompt, "completion_tokens": tokens,
                                 "total_tokens": prompt + tokens,
                                 "prompt_tokens_details": {"cached_tokens": cached}}
                        timings = {"prompt_n": data["prefill_tokens"], "cache_n": cached, "predicted_n": tokens,
                                   "prompt_per_second": data["prefill_tok_s"],
                                   "predicted_per_second": data["tok_s"],
                                   "predicted_ms": data["decode_secs"] * 1000}
                        if prefill_secs is not None:
                            timings["prompt_ms"] = prefill_secs * 1000
                        finish = "length" if data["tokens"] >= request["max_tokens"] else "stop"
                        content, calls = decode_calls("".join(pieces), tools) if tools else ("".join(pieces), [])
                        if validator is not None and not calls:
                            try:
                                parsed = json.loads(content)
                                if not validator.is_valid(parsed):
                                    raise ValueError("JSON did not match the requested schema.")
                                content = json.dumps(parsed, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                            except Exception as exc:
                                raise ValueError("The model did not return valid JSON for the requested schema.") from exc
                        if required and not calls:
                            raise ValueError("Model did not produce the required tool call.")
                        if calls:
                            finish = "tool_calls"
                            LAST_CALLS.update((call["id"], request["cache_session"]) for call in calls)
                        if streaming:
                            if (tools or validator is not None) and content:
                                emit({"content": content})
                            if calls:
                                emit({"tool_calls": [dict(call, index=i) for i, call in enumerate(calls)]})
                            emit({}, finish)
                            stats = dict(metadata, object="chat.completion.chunk", choices=[],
                                         usage=usage, timings=timings)
                            self.wfile.write(("data: " + json.dumps(stats) + "\n\n").encode())
                            self.wfile.write(b"data: [DONE]\n\n")
                        else:
                            message = {"role": "assistant", "content": content or (None if calls else "")}
                            if calls:
                                message["tool_calls"] = calls
                            self.json_reply(200, dict(metadata, object="chat.completion", choices=[
                                {"index": 0, "message": message,
                                 "finish_reason": finish}
                            ], usage=usage, timings=timings))
                        return
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, ValueError) as exc:
            code = 400 if str(exc).startswith("context full:") else 502
            if started:
                self.wfile.write(("data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n").encode())
            else:
                self.error(code, str(exc))
        finally:
            LOCK.release()


if __name__ == "__main__":
    port = int(os.environ.get("STREAMOE_PORT", "8078"))
    ThreadingHTTPServer((os.environ.get("STREAMOE_BIND", "127.0.0.1"), port), Handler).serve_forever()

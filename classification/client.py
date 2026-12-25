import hashlib
import json
import urllib.error
import urllib.request
from time import sleep

PORTS = (8010, 8011, 8012, 8013, 8014)
ARMS = ("unaware", "aware")
OPTIONS = dict(
    temperature=0,
    seed=684,
    max_tokens=97,
    chat_template_kwargs=dict(enable_thinking=False),
    structured_outputs={"regex": "[01]"},
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encode(value))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def check(ok, error):
    if not ok:
        raise ValueError(error)


def turn(role, content):
    return {"role": role, "content": content}


class Client:
    def __init__(self, port, model=None):
        check(1 <= port <= 65535, "Invalid port")
        self.port = port
        self.base = f"http://127.0.0.1:{port}/v1/"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.opener.open(self.base + "models", timeout=15) as stream:
            available = {item["id"] for item in json.load(stream)["data"] if item.get("id")}
        check(available, f"No model available on port {port}")
        if model is None:
            check(len(available) == 1, f"Multiple models on port {port}, specify --model")
            model = next(iter(available))
        check(model in available, f"Requested model unavailable on port {port}")
        self.model = model
        self.signature = digest(dict(model=model, **OPTIONS))

    def predict(self, messages):
        payload = dict(model=self.model, messages=messages, **OPTIONS)
        request = urllib.request.Request(
            self.base + "chat/completions",
            data=encode(payload),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(4):
            try:
                with self.opener.open(request, timeout=900) as reply:
                    obj = json.load(reply)
                break
            except urllib.error.HTTPError as e:
                detail = e.read(400).decode(errors="replace")
                if (e.code < 500 and e.code != 429) or attempt == 3:
                    raise RuntimeError(f"{e.code} {detail}") from e
            except (TimeoutError, ConnectionError, urllib.error.URLError):
                if attempt == 3:
                    raise
            sleep(2 ** (attempt + 1))
        item = obj["choices"][0]
        pred = (item["message"].get("content") or "").strip()
        check(
            obj["model"] == self.model and item["finish_reason"] == "stop",
            "Unexpected model or stop",
        )
        check(pred in ("0", "1"), "Expected a single binary digit")
        usage = obj.get("usage") or {}
        reason = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        check(reason == 0, f"Unexpected reasoning tokens: {reason}")
        return dict(
            pred=pred,
            prompt=usage.get("prompt_tokens"),
            generated=usage.get("completion_tokens"),
            reasoning=reason,
            attempts=attempt + 1,
            port=self.port,
        )

import random
import requests

class ToolError(Exception):
    transient = False

class TransientToolError(ToolError):
    transient = True

FAULT = {"tool": None, "rate": 0.0, "rng": random.Random(0)}

def set_fault(tool, rate: float, seed: int = 0) -> None:
    FAULT.update(tool=tool, rate=rate, rng=random.Random(seed))

def _post(url: str, body: dict, timeout: float) -> dict:
    try:
        r = requests.post(url, json=body, timeout=timeout)
    except (requests.Timeout, requests.ConnectionError) as e:
        raise TransientToolError(f"{type(e).__name__}: service unreachable") from e
    if r.status_code >= 500 or r.status_code == 429:
        raise TransientToolError(f"HTTP {r.status_code} from {url.rsplit('/', 1)[-1]}")
    if r.status_code >= 400:
        raise ToolError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()

def retrieve(a: dict, args: dict) -> dict:
    q = str(args.get("query", "")).strip()
    if not q:
        raise ToolError("query (non-empty string) is required")
    j = _post(f"{a['llm_url']}/retrieve", {"query": q[:500]}, a["tool_timeout_s"])
    return {"chunks": [{"doc_id": c["doc_id"], "score": round(c["score"], 3), "text": c["text"][:400]}
                       for c in j["chunks"]]}

def predict(a: dict, args: dict) -> dict:
    if not str(args.get("comment_text", "")).strip():
        raise ToolError("comment_text (non-empty string) is required")
    try:
        pub = int(args["publication_id"])
    except (KeyError, TypeError, ValueError):
        raise ToolError("publication_id (integer) is required")
    parent = args.get("parent_id")
    body = {"comment_text": str(args["comment_text"])[:2000], "publication_id": pub,
            "parent_id": None if parent in (None, "", "null") else int(parent)}
    j = _post(f"{a['ml_url']}/predict", body, a["tool_timeout_s"])
    return {"toxicity_score": round(j["toxicity_score"], 3), "decision": j["decision"],
            "model_version": j["model_version"]}

TOOLS = {"retrieve": retrieve, "predict": predict}

def call_tool(name: str, a: dict, args: dict) -> dict:
    if FAULT["tool"] == name and FAULT["rng"].random() < FAULT["rate"]:
        raise TransientToolError("HTTP 503 Service Unavailable (fault injected on purpose)")
    return TOOLS[name](a, args)
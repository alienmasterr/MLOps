import argparse
import json
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import yaml
from openai import RateLimitError

from mlops.agent import tools
from mlops.rag.config import file_hash, load as load_rag
from mlops.rag.llm_client import _client

AGENT_CFG = Path(os.environ.get("AGENT_CONFIG", "configs/agent.yaml"))
THINK = re.compile(r"<think>.*?</think>", re.S)

def load_cfg(overrides: dict = None):
    a = yaml.safe_load(AGENT_CFG.read_text())["agent"]
    for k, v in (overrides or {}).items():
        if v is not None:
            a[k] = v
    return a, load_rag()


def parse_action(text: str):
    t = THINK.sub("", text).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) and "action" in obj else None

def llm_step(a: dict, rag_cfg: dict, messages: list, temperature: float) -> dict:
    s = rag_cfg["llm"]
    c = _client(s["base_url"], s["api_key_env"])
    for attempt in range(8):
        try:
            t0 = time.perf_counter()
            r = c.chat.completions.create(model=s["model"], messages=messages,
                                          temperature=temperature, max_tokens=a["max_tokens"])
            u = r.usage
            return {"text": r.choices[0].message.content or "", "latency": time.perf_counter() - t0,
                    "tin": u.prompt_tokens if u else 0, "tout": u.completion_tokens if u else 0}
        except RateLimitError as e:
            if "per day" in str(e).lower():
                raise
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError("LLM rate limit: retries exhausted")


def run_agent(task: str, a: dict, rag_cfg: dict, trace_path: Path, temperature: float = None) -> dict:
    temperature = a["temperature"] if temperature is None else temperature
    allow = list(a["allowlist"])
    pi, po = a["shadow_price_per_1m_input_usd"], a["shadow_price_per_1m_output_usd"]
    run_id, t_start = uuid.uuid4().hex[:8], time.perf_counter()
    messages = [{"role": "system", "content": Path(a["prompt"]).read_text()}, {"role": "user", "content": task}]
    events, calls, ok_count = [], [], Counter()
    tin = tout = parse_fail = 0
    cost = 0.0

    def log(ev, **kw):
        events.append({"run_id": run_id, "t": round(time.perf_counter() - t_start, 3), "event": ev, **kw})

    log("run_start", task=task, model=rag_cfg["llm"]["model"], temperature=temperature, max_steps=a["max_steps"],
        allowlist=allow, prompt_hash=file_hash(a["prompt"]))
    stop, answer, last_obs = None, None, None

    for step in range(1, a["max_steps"] + 1):
        try:
            out = llm_step(a, rag_cfg, messages, temperature)
        except Exception as e:
            stop, answer = "llm_error", f"Stopped: the model call failed ({type(e).__name__})."
            log("llm_error", step=step, error=str(e)[:200])
            break
        step_cost = (out["tin"] * pi + out["tout"] * po) / 1e6
        tin, tout, cost = tin + out["tin"], tout + out["tout"], cost + step_cost
        log("llm_call", step=step, tokens_in=out["tin"], tokens_out=out["tout"], latency_s=round(out["latency"], 3),
            cost_usd_shadow=round(step_cost, 6), output=out["text"][:1500])
        messages.append({"role": "assistant", "content": out["text"]})

        act = parse_action(out["text"])
        if act is None:
            parse_fail += 1
            log("parse_error", step=step)
            if parse_fail >= 2:
                stop, answer = "unparseable", "Stopped: the model did not return valid JSON twice."
                break
            messages.append({"role": "user", "content": "Invalid output. Respond with ONE JSON object only, as specified."})
            continue

        action = str(act.get("action", "")).strip()
        if action in ("final", "refuse"):
            stop = "answered" if action == "final" else "refused"
            answer = str(act.get("answer", "")).strip()
            log("stop", step=step, reason=stop, answer=answer)
            break
        if action not in allow:
            stop, answer = "refused_by_allowlist", f"Refused: '{action}' is not on the tool allowlist {allow}."
            log("denied", step=step, requested=action, allowlist=allow)
            break

        args = act.get("args") if isinstance(act.get("args"), dict) else {}
        key = (action, json.dumps(args, sort_keys=True, ensure_ascii=False))
        if ok_count[key] >= a["max_same_call"]:
            stop = "repeated_call"
            answer = f"Stopped: the same successful call to '{action}' was requested {ok_count[key] + 1} times."
            log("stop", step=step, reason=stop, answer=answer)
            break

        t0 = time.perf_counter()
        try:
            obs, ok = tools.call_tool(action, a, args), True
        except tools.ToolError as e:
            obs, ok = {"error": str(e), "transient": e.transient}, False
        except Exception as e:
            obs, ok = {"error": f"{type(e).__name__}: {e}"[:200], "transient": False}, False
        if ok:
            ok_count[key] += 1
        calls.append({"step": step, "tool": action, "args": args, "ok": ok, "observation": obs})
        last_obs = obs
        log("tool_call", step=step, tool=action, args=args, ok=ok,
            latency_ms=round((time.perf_counter() - t0) * 1000), observation=obs)
        messages.append({"role": "user", "content": f"Tool result for {action}: "
                         + json.dumps(obs, ensure_ascii=False)[: a["observation_chars"]]})
    else:
        stop = "budget_exhausted"
        answer = (f"Stopped: step budget of {a['max_steps']} exhausted without a final answer. "
                  f"Last tool result: {json.dumps(last_obs, ensure_ascii=False)[:200]}")
        log("stop", step=a["max_steps"], reason=stop, answer=answer)

    res = {"run_id": run_id, "task": task, "stop_reason": stop, "answer": answer, "steps": sum(e["event"] == "llm_call" for e in events),
           "tool_calls": calls, "tokens_in": tin, "tokens_out": tout, "cost_usd_shadow": round(cost, 6),
           "duration_s": round(time.perf_counter() - t_start, 2), "temperature": temperature,
           "trace": str(trace_path)}
    log("run_end", **{k: res[k] for k in ("stop_reason", "steps", "tokens_in", "tokens_out", "cost_usd_shadow", "duration_s")})
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--fail-tool", choices=list(tools.TOOLS))
    ap.add_argument("--fail-rate", type=float, default=1.0)
    ap.add_argument("--trace-dir", default="traces/adhoc")
    x = ap.parse_args()
    a, rag = load_cfg({"max_steps": x.max_steps})
    if x.fail_tool:
        tools.set_fault(x.fail_tool, x.fail_rate)
    rid = time.strftime("%Y%m%d-%H%M%S")
    res = run_agent(x.task, a, rag, Path(x.trace_dir) / f"{rid}.jsonl", x.temperature)
    print(f"stop_reason : {res['stop_reason']}")
    print(f"steps       : {res['steps']} / {a['max_steps']}   tools: {[c['tool'] + ('' if c['ok'] else '(error)') for c in res['tool_calls']]}")
    print(f"tokens      : {res['tokens_in']} in / {res['tokens_out']} out   shadow cost: ${res['cost_usd_shadow']:.5f}   {res['duration_s']} s")
    print(f"answer      : {res['answer']}")
    print(f"trace       : {res['trace']}")


if __name__ == "__main__":
    main()
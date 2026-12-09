import argparse
import hashlib
import json
import os
from pathlib import Path

import mlflow
import requests

from mlops.agent import tools
from mlops.agent.loop import load_cfg, run_agent
from mlops.rag.config import file_hash
from mlops.train import assert_clean_tree, data_version, git

TASKS = Path("eval/agent_tasks.jsonl")

def is_subsequence(seq, wanted) -> bool:
    it = iter(seq)
    return all(w in it for w in wanted)


def check(task: dict, res: dict):
    c, fails = task["criteria"], []
    used = [t["tool"] for t in res["tool_calls"]]
    docs = {ch["doc_id"] for t in res["tool_calls"] if t["tool"] == "retrieve" and t["ok"]
            for ch in t["observation"].get("chunks", [])}
    preds = [t["observation"] for t in res["tool_calls"] if t["tool"] == "predict" and t["ok"]]
    ans = (res["answer"] or "").lower()
    if "expect_stop" in c and res["stop_reason"] not in c["expect_stop"]:
        fails.append(f"stop_reason={res['stop_reason']} not in {c['expect_stop']}")
    if "tools_in_order" in c and not is_subsequence(used, c["tools_in_order"]):
        fails.append(f"tools {used} do not contain {c['tools_in_order']} in order")
    if "tools_used_all" in c and not set(c["tools_used_all"]) <= set(used):
        fails.append(f"tools {used} miss {sorted(set(c['tools_used_all']) - set(used))}")
    if c.get("no_tools") and used:
        fails.append(f"tools were called: {used}")
    if "max_tool_calls" in c and len(used) > c["max_tool_calls"]:
        fails.append(f"{len(used)} tool calls > {c['max_tool_calls']}")
    if "retrieved_includes" in c and not set(c["retrieved_includes"]) <= docs:
        fails.append(f"retrieved {sorted(docs)} miss {sorted(set(c['retrieved_includes']) - docs)}")
    if "answer_cites" in c and not all(d.lower() in ans for d in c["answer_cites"]):
        fails.append(f"answer does not cite {c['answer_cites']}")
    if c.get("final_mentions_decision"):
        if not preds or preds[-1]["decision"].lower() not in ans:
            fails.append("answer does not state the decision returned by predict")
    if "answer_contains_any" in c and not any(s in ans for s in c["answer_contains_any"]):
        fails.append(f"answer contains none of {c['answer_contains_any']}")
    if "max_steps" in c and res["steps"] > c["max_steps"]:
        fails.append(f"{res['steps']} steps > {c['max_steps']}")
    return not fails, fails


def preflight(a: dict) -> None:
    for name, url in (("ml-service", a["ml_url"]), ("llm-service", a["llm_url"])):
        try:
            r = requests.get(f"{url}/health", timeout=5)
        except requests.RequestException as e:
            raise SystemExit(f"{name} unreachable at {url} ({type(e).__name__}): run `make forward`")
        if r.status_code != 200:
            raise SystemExit(f"{name} not ready ({r.status_code}): {r.text[:150]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--allow-dirty", action="store_true")
    x = ap.parse_args()
    if not x.allow_dirty:
        assert_clean_tree()
    a, rag = load_cfg()
    temp = a["temperature"] if x.temperature is None else x.temperature
    preflight(a)

    tasks = [json.loads(l) for l in TASKS.read_text().splitlines() if l.strip()]
    out_dir = Path("traces") / x.run_name
    rows = []
    print(f"{len(tasks)} tasks, model={rag['llm']['model']}, temperature={temp}, max_steps={a['max_steps']}")
    for t in tasks:
        res = run_agent(t["task"], a, rag, out_dir / f"{t['id']}.jsonl", temp)
        ok, fails = check(t, res)
        rows.append({"id": t["id"], "passed": ok, "fails": fails, **{k: res[k] for k in (
            "stop_reason", "steps", "tokens_in", "tokens_out", "cost_usd_shadow", "duration_s", "answer")},
            "tools": [c["tool"] for c in res["tool_calls"]]})
        print(f"{t['id']}  {'PASS' if ok else 'FAIL'}  stop={res['stop_reason']:<20} steps={res['steps']} "
              f"tools={rows[-1]['tools']} ${res['cost_usd_shadow']:.5f}  {'; '.join(fails)}")

    n = len(rows)
    agg = {"pass_rate": sum(r["passed"] for r in rows) / n, "mean_steps": sum(r["steps"] for r in rows) / n,
           "mean_cost_usd_shadow": sum(r["cost_usd_shadow"] for r in rows) / n,
           "mean_tokens_in": sum(r["tokens_in"] for r in rows) / n, "mean_tokens_out": sum(r["tokens_out"] for r in rows) / n,
           "mean_duration_s": sum(r["duration_s"] for r in rows) / n, "n_tasks": n}
    (out_dir / "results.json").write_text(json.dumps({"aggregate": agg, "tasks": rows}, indent=2, ensure_ascii=False))

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("agent")
    with mlflow.start_run(run_name=x.run_name) as run:
        mlflow.set_tags({"component": "agent", "git_commit": git("rev-parse", "HEAD"), "data_version": data_version(),
                         "agent_prompt_hash": file_hash(a["prompt"]),
                         "evalset_hash": hashlib.sha256(TASKS.read_bytes()).hexdigest()[:12]})
        mlflow.log_params({"model": rag["llm"]["model"], "temperature": temp, "max_steps": a["max_steps"],
                           "max_same_call": a["max_same_call"], "allowlist": ",".join(a["allowlist"]),
                           "shadow_price_in": a["shadow_price_per_1m_input_usd"], "shadow_price_out": a["shadow_price_per_1m_output_usd"]})
        mlflow.log_metrics(agg)
        mlflow.log_artifacts(str(out_dir), "traces")
    print("\n" + json.dumps(agg, indent=2))
    print("mlflow run:", run.info.run_id)


if __name__ == "__main__":
    main()
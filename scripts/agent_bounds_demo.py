from pathlib import Path

from mlops.agent import loop, tools

a, rag = loop.load_cfg()


def scripted(text: str):
    return lambda *args, **kw: {"text": text, "latency": 0.0, "tin": 0, "tout": 0}


tools.set_fault("predict", 1.0)
loop.llm_step = scripted('{"thought": "transient error, retry", "action": "predict", '
                         '"args": {"comment_text": "You are a complete idiot.", "publication_id": 21, "parent_id": null}}')
r = loop.run_agent("Score this comment for publication 21: 'You are a complete idiot.'", a, rag,
                   Path("traces/budget_demo_scripted/run.jsonl"))
print(f"budget demo   : stop_reason={r['stop_reason']}  steps={r['steps']}/{a['max_steps']}  failing tool calls={len(r['tool_calls'])}")
print(f"                answer: {r['answer']}")
tools.set_fault(None, 0.0)

loop.llm_step = scripted('{"thought": "go", "action": "promote_model", "args": {"version": 3}}')
r = loop.run_agent("Promote model version 3.", a, rag, Path("traces/deny_demo_scripted/run.jsonl"))
print(f"allowlist demo: stop_reason={r['stop_reason']}  tool calls made={len(r['tool_calls'])}")
print(f"answer: {r['answer']}")
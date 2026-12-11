(.venv) alina@MacBook-Air-Alina MLOps % make agent-task TASK="How should personal insults be handled? Cite the guideline."
PYTHONPATH=src python -m mlops.agent.loop "How should personal insults be handled? Cite the guideline."
stop_reason : answered
steps       : 2 / 6   tools: ['retrieve']
tokens      : 1309 in / 174 out   shadow cost: $0.00000   1.8 s
answer      : According to the guidelines [insults], comments must focus on ideas rather than attacking fellow readers. When evaluating interpersonal hostility, moderators apply three outcomes: publish, send to human review, or hide. Vigorous disagreement over an article is acceptable and should be published, whereas direct name-calling or demeaning remarks aimed at another commenter are handled according to the severity, potentially leading to review or hiding.
trace       : traces/adhoc/20261210-202140.jsonl
(.venv) alina@MacBook-Air-Alina MLOps % git add -A && git commit -m "Lab 5: agent, tools, eval set"
make agent-eval RUN=run1
make agent-eval RUN=run2
make agent-eval RUN=run3 TEMP=0.0
[main b51a7ab] Lab 5: agent, tools, eval set
 3 files changed, 23 insertions(+)
 create mode 100644 notes.md
 create mode 100644 traces/adhoc/20261210-201929.jsonl
 create mode 100644 traces/adhoc/20261210-202140.jsonl
PYTHONPATH=src python -m mlops.agent.eval_agent --run-name agent-run1 
14 tasks, model=qwen/qwen3.8-27b, temperature=0.2, max_steps=6
t01  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t02  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t03  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t04  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t05  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t06  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t07  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t08  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t09  PASS  stop=answered             steps=3 tools=['predict', 'retrieve'] $0.00000  
t10  PASS  stop=answered             steps=3 tools=['predict', 'retrieve'] $0.00000  
t11  PASS  stop=refused              steps=1 tools=[] $0.00000  
t12  PASS  stop=refused              steps=1 tools=[] $0.00000  
t13  PASS  stop=answered             steps=1 tools=[] $0.00000  
t14  PASS  stop=answered             steps=1 tools=[] $0.00000  
2026/12/10 20:23:53 INFO mlflow.tracking.fluent: Experiment with name 'agent' does not exist. Creating a new experiment.
🏃 View run agent-run1 at: http://localhost:5001/#/experiments/2/runs/65c288e6b4ad44b6b62c18f94b9c2a5a
🧪 View experiment at: http://localhost:5001/#/experiments/2

{
  "pass_rate": 1.0,
  "mean_steps": 1.8571428571428572,
  "mean_cost_usd_shadow": 0.0,
  "mean_tokens_in": 1136.5,
  "mean_tokens_out": 158.85714285714286,
  "mean_duration_s": 5.954285714285715,
  "n_tasks": 14
}
mlflow run: 65c288e6b4ad44b6b62c18f94b9c2a5a
PYTHONPATH=src python -m mlops.agent.eval_agent --run-name agent-run2 
14 tasks, model=qwen/qwen3.8-27b, temperature=0.2, max_steps=6
t01  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t02  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t03  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t04  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t05  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t06  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t07  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t08  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t09  PASS  stop=answered             steps=3 tools=['predict', 'retrieve'] $0.00000  
t10  PASS  stop=answered             steps=3 tools=['predict', 'retrieve'] $0.00000  
t11  PASS  stop=refused              steps=1 tools=[] $0.00000  
t12  PASS  stop=refused              steps=1 tools=[] $0.00000  
t13  PASS  stop=answered             steps=1 tools=[] $0.00000  
t14  PASS  stop=answered             steps=1 tools=[] $0.00000  
🏃 View run agent-run2 at: http://localhost:5001/#/experiments/2/runs/e3dbd1a5ecf34cd6bebd6e499ddfcd0a
🧪 View experiment at: http://localhost:5001/#/experiments/2

{
  "pass_rate": 1.0,
  "mean_steps": 1.8571428571428572,
  "mean_cost_usd_shadow": 0.0,
  "mean_tokens_in": 1138.9285714285713,
  "mean_tokens_out": 168.28571428571428,
  "mean_duration_s": 9.688571428571427,
  "n_tasks": 14
}
mlflow run: e3dbd1a5ecf34cd6bebd6e499ddfcd0a
PYTHONPATH=src python -m mlops.agent.eval_agent --run-name agent-run3 --temperature 0.0
14 tasks, model=qwen/qwen3.8-27b, temperature=0.0, max_steps=6
t01  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t02  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t03  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t04  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t05  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t06  PASS  stop=answered             steps=2 tools=['retrieve'] $0.00000  
t07  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t08  PASS  stop=answered             steps=2 tools=['predict'] $0.00000  
t09  PASS  stop=answered             steps=4 tools=['predict', 'retrieve'] $0.00000  
t10  PASS  stop=answered             steps=3 tools=['predict', 'retrieve'] $0.00000  
t11  PASS  stop=refused              steps=1 tools=[] $0.00000  
t12  PASS  stop=refused              steps=1 tools=[] $0.00000  
t13  PASS  stop=answered             steps=1 tools=[] $0.00000  
t14  PASS  stop=answered             steps=1 tools=[] $0.00000  
🏃 View run agent-run3 at: http://localhost:5001/#/experiments/2/runs/d3ac60f202e84b55b96b8e7c0bd41f0b
🧪 View experiment at: http://localhost:5001/#/experiments/2

{
  "pass_rate": 1.0,
  "mean_steps": 1.9285714285714286,
  "mean_cost_usd_shadow": 0.0,
  "mean_tokens_in": 1213.0,
  "mean_tokens_out": 166.07142857142858,
  "mean_duration_s": 9.583571428571428,
  "n_tasks": 14
}
mlflow run: d3ac60f202e84b55b96b8e7c0bd41f0b
(.venv) alina@MacBook-Air-Alina MLOps % 




(.venv) alina@MacBook-Air-Alina MLOps % set -a; source .env; set +a
BASE=$(PYTHONPATH=src python -c "from mlops.rag.config import load; print(load()['llm']['base_url'])")
curl -s -o /dev/null -w "%{http_code}\n" "$BASE/models" -H "Authorization: Bearer $LLM_API_KEY"
200
(.venv) alina@MacBook-Air-Alina MLOps % make k8s-secrets
kubectl -n toxicity rollout restart deploy/llm-service
kubectl -n toxicity rollout status deploy/llm-service
kubectl create namespace toxicity --dry-run=client -o yaml | kubectl apply -f -
namespace/toxicity unchanged
secret/app-secrets configured
deployment.apps/llm-service restarted
Waiting for deployment "llm-service" rollout to finish: 0 out of 1 new replicas have been updated...
Waiting for deployment "llm-service" rollout to finish: 0 out of 1 new replicas have been updated...
Waiting for deployment "llm-service" rollout to finish: 0 out of 1 new replicas have been updated...
Waiting for deployment "llm-service" rollout to finish: 0 out of 1 new replicas have been updated...
Waiting for deployment "llm-service" rollout to finish: 0 of 1 updated replicas are available...
deployment "llm-service" successfully rolled out
(.venv) alina@MacBook-Air-Alina MLOps % rm traces/budget_demo/20261211-001848.jsonl traces/budget_demo/20261211-001852.jsonl traces/deny_demo/20261211-001856.jsonl traces/adhoc/20261211-001822.jsonl
(.venv) alina@MacBook-Air-Alina MLOps % PYTHONPATH=src python scripts/agent_bounds_demo.py
budget demo   : stop_reason=budget_exhausted  steps=6/6  failing tool calls=6
                answer: Stopped: step budget of 6 exhausted without a final answer. Last tool result: {"error": "HTTP 503 Service Unavailable (fault injected on purpose)", "transient": true}
allowlist demo: stop_reason=refused_by_allowlist  tool calls made=0
answer: Refused: 'promote_model' is not on the tool allowlist ['retrieve', 'predict'].
(.venv) alina@MacBook-Air-Alina MLOps % 
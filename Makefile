-include .env
export

PY        ?= python
COMPOSE   ?= docker compose
MONTH     ?= 2017-05
SRC       ?= ~/Downloads/jigsaw-unintended-bias-in-toxicity-classification/all_data.csv
MODEL_VERSION ?= 1
AF        = $(COMPOSE) exec -T airflow-scheduler airflow
PSQL      = $(COMPOSE) exec -T postgres psql -U $(POSTGRES_USER) -d warehouse

.PHONY: up down nuke logs sample version-data dvc-creds pull-data \
        trigger trigger-logical backfill break-null break-range trigger-broken count \
        train train-register leaky reproduce

up:
	$(COMPOSE) up -d --build
down:
	$(COMPOSE) down
nuke:
	$(COMPOSE) down -v
logs:
	$(COMPOSE) logs -f --tail=100

sample:
	$(PY) scripts/sample_data.py --src "$(SRC)" --out data/raw --per-month 25000 --seed 42
version-data:
	dvc add data/raw
	dvc push
	@grep md5 data/raw.dvc
dvc-creds:
	dvc remote modify --local minio access_key_id $(MINIO_ROOT_USER)
	dvc remote modify --local minio secret_access_key $(MINIO_ROOT_PASSWORD)
pull-data: dvc-creds
	dvc pull
	@echo "data/raw.dvc checksum:" && grep md5 data/raw.dvc

trigger:
	$(AF) dags trigger toxicity_etl --conf '{"batch_month": "$(MONTH)"}'
trigger-logical:
	$(AF) dags trigger toxicity_etl --logical-date "$(MONTH)-01T00:00:00+00:00"
backfill:
	$(AF) backfill create --dag-id toxicity_etl \
	  --from-date 2016-03-01 --to-date 2017-10-01 --max-active-runs 1
break-null:
	$(PY) scripts/make_broken_batch.py --month $(MONTH) --mode null_text
break-range:
	$(PY) scripts/make_broken_batch.py --month $(MONTH) --mode bad_range
trigger-broken:
	$(AF) dags trigger toxicity_etl \
	  --conf '{"batch_month": "$(MONTH)", "raw_dir": "/opt/airflow/data/broken"}'
count:
	$(PSQL) -c "SELECT 'comments' t, count(*) FROM dwh.comments WHERE batch_month='$(MONTH)' \
	            UNION ALL SELECT 'features', count(*) FROM features.comment_features WHERE batch_month='$(MONTH)'"

train:
	PYTHONPATH=src $(PY) -m mlops.train
train-register:
	PYTHONPATH=src $(PY) -m mlops.train --register
leaky:
	PYTHONPATH=src $(PY) -m mlops.train --leaky-demo
reproduce:
	PYTHONPATH=src $(PY) -m mlops.reproduce --model-version $(MODEL_VERSION) --tol 0.005


LLM_MODEL ?= Qwen/Qwen2.5-0.5B-Instruct
RAGPY     = PYTHONPATH=src $(PY)

.PHONY: llm-up llm-down rag-corpus rag-questions rag-check rag-index \
        llm-zeroshot llm-rag rag-eval rag-sweep-chunk rag-sweep-topk

llm-up:
	docker run -d --rm --name vllm -p 8000:8000 --shm-size=1g \
	  -v $(HOME)/.cache/huggingface:/root/.cache/huggingface \
	  vllm-cpu-env --model $(LLM_MODEL)
llm-down:
	docker stop vllm

rag-corpus:     ; $(RAGPY) scripts/gen_corpus.py
rag-questions:  ; $(RAGPY) scripts/gen_eval_questions.py
rag-check:      ; $(RAGPY) -m mlops.rag.eval_rag --check-only
rag-index:      ; $(RAGPY) -m mlops.rag.ingest

llm-zeroshot:   ; $(RAGPY) -m mlops.rag.classify_llm
llm-rag:        ; $(RAGPY) -m mlops.rag.classify_llm --retrieval
rag-eval:       ; $(RAGPY) -m mlops.rag.eval_rag

rag-sweep-chunk:
	for s in 60 120 240; do \
	  $(RAGPY) -m mlops.rag.ingest --override chunking.size_words=$$s && \
	  $(RAGPY) -m mlops.rag.eval_rag --override chunking.size_words=$$s --run-name chunk-$$s || exit 1; \
	done
	$(RAGPY) -m mlops.rag.ingest        # повернути індекс до значень з configs/rag.yaml
rag-sweep-topk:
	for k in 1 3 5; do \
	  $(RAGPY) -m mlops.rag.eval_rag --override retrieval.top_k=$$k --run-name topk-$$k || exit 1; \
	done

# ======================= Lab 4 =======================
TAG     := $(shell git rev-parse --short=12 HEAD)
NS      := toxicity
KUBECTL := kubectl -n $(NS)
DENV    := eval $$(minikube docker-env) &&
VERSION ?= 1

.PHONY: lab4-up lab4-down compose-core minikube-start check-clean images k8s-secrets k8s-config k8s-apply \
        wait smoke status forward monitoring-reference drift-now drift-logs health \
        test-missing-model promote-demo rollback

lab4-up: compose-core minikube-start images k8s-secrets k8s-config k8s-apply wait smoke
lab4-down:
	minikube delete

compose-core:
	-docker compose stop airflow-apiserver airflow-scheduler airflow-dag-processor
	docker compose up -d postgres minio minio-init mlflow
	PYTHONPATH=src $(PY) scripts/ensure_model.py

minikube-start:
	minikube start --driver=docker --memory=4096 --cpus=2 --kubernetes-version=v1.30.0

check-clean:
	@test -z "$$(git status --porcelain --untracked-files=no)" || \
	  (echo "git tree is dirty: image tag would not equal the code. Commit first."; exit 1)

images: check-clean
	$(DENV) docker build -t toxicity-ml:$(TAG)    --build-arg GIT_COMMIT=$(TAG) -f services/ml/Dockerfile .
	$(DENV) docker build -t toxicity-llm:$(TAG)   --build-arg GIT_COMMIT=$(TAG) -f services/llm/Dockerfile .
	$(DENV) docker build -t toxicity-drift:$(TAG) --build-arg GIT_COMMIT=$(TAG) -f monitoring/Dockerfile .
	$(DENV) docker build -t mlops-mlflow:3.16.1 docker/mlflow

k8s-secrets:
	kubectl create namespace $(NS) --dry-run=client -o yaml | kubectl apply -f -
	@$(KUBECTL) create secret generic app-secrets \
	  --from-literal=WAREHOUSE_URL='$(subst localhost,host.minikube.internal,$(WAREHOUSE_URL))' \
	  --from-literal=MLFLOW_BACKEND_URI='postgresql+psycopg2://$(POSTGRES_USER):$(POSTGRES_PASSWORD)@host.minikube.internal:5433/mlflow' \
	  --from-literal=AWS_ACCESS_KEY_ID='$(MINIO_ROOT_USER)' \
	  --from-literal=AWS_SECRET_ACCESS_KEY='$(MINIO_ROOT_PASSWORD)' \
	  --from-literal=LLM_API_KEY='$(LLM_API_KEY)' \
	  --from-literal=GRAFANA_PASSWORD='$(GRAFANA_PASSWORD)' \
	  --dry-run=client -o yaml | $(KUBECTL) apply -f -

k8s-config:
	$(KUBECTL) create configmap prometheus-config --from-file=monitoring/prometheus.yml --from-file=monitoring/rules.yml --dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) create configmap grafana-ds --from-file=monitoring/grafana/datasource.yaml --dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) create configmap grafana-provider --from-file=monitoring/grafana/provider.yaml --dry-run=client -o yaml | $(KUBECTL) apply -f -
	$(KUBECTL) create configmap grafana-dashboard --from-file=dashboard.json=monitoring/grafana/dashboard.json --dry-run=client -o yaml | $(KUBECTL) apply -f -
	@sed -e 's|__EMAIL_TO__|$(ALERT_EMAIL_TO)|' -e 's|__SMTP_USER__|$(SMTP_USER)|g' -e 's|__SMTP_PASSWORD__|$(SMTP_APP_PASSWORD)|' monitoring/alertmanager.yml.tpl > /tmp/alertmanager.yml
	@$(KUBECTL) create secret generic alertmanager-config --from-file=alertmanager.yml=/tmp/alertmanager.yml --dry-run=client -o yaml | $(KUBECTL) apply -f -
	rm -f /tmp/alertmanager.yml

k8s-apply:
	for f in k8s/*.yaml; do sed 's/__TAG__/$(TAG)/g' $$f | kubectl apply -f - || exit 1; done
	$(KUBECTL) rollout restart deploy/prometheus deploy/alertmanager deploy/grafana

wait:
	for d in mlflow pushgateway alertmanager prometheus grafana ml-service llm-service; do \
	  $(KUBECTL) rollout status deploy/$$d --timeout=600s || exit 1; done

smoke:
	@$(KUBECTL) port-forward svc/ml-service 18000:8000 >/dev/null 2>&1 & PF=$$!; sleep 5; \
	curl -sf http://localhost:18000/health && echo && \
	curl -sf -X POST http://localhost:18000/predict -H 'Content-Type: application/json' \
	  -d '{"comment_text":"You are an idiot","publication_id":21}'; RC=$$?; echo; kill $$PF; exit $$RC

status:
	$(KUBECTL) get pods,svc

forward:
	@echo "grafana :3000  prometheus :9090  alertmanager :9093  ml :8001  llm :8002  mlflow(cluster) :5002  (Ctrl-C stops all)"
	@trap 'kill 0' INT TERM; \
	$(KUBECTL) port-forward svc/grafana 3000:3000 & \
	$(KUBECTL) port-forward svc/prometheus 9090:9090 & \
	$(KUBECTL) port-forward svc/alertmanager 9093:9093 & \
	$(KUBECTL) port-forward svc/ml-service 8001:8000 & \
	$(KUBECTL) port-forward svc/llm-service 8002:8000 & \
	$(KUBECTL) port-forward svc/mlflow 5002:5000 & \
	wait

monitoring-reference:
	PYTHONPATH=src $(PY) monitoring/build_reference.py

drift-now:
	$(KUBECTL) create job --from=cronjob/drift-job drift-manual-$$(date +%s)
drift-logs:
	@POD=$$($(KUBECTL) get pods -l app=drift-job --sort-by=.metadata.creationTimestamp -o name | tail -1); \
	echo $$POD; $(KUBECTL) logs $$POD | grep -vE "collation|DETAIL|HINT|RuntimeWarning|terms ="

health:
	@$(KUBECTL) port-forward svc/ml-service 18000:8000 >/dev/null 2>&1 & PF=$$!; sleep 4; \
	curl -s http://localhost:18000/health; echo; kill $$PF

test-missing-model:
	$(KUBECTL) set env deploy/ml-service MODEL_ALIAS=does-not-exist
	sleep 40
	$(KUBECTL) get pods -l app=ml-service
	$(KUBECTL) get endpoints ml-service
	-$(KUBECTL) describe pod -l app=ml-service | grep -iE "Readiness|Unhealthy|503"
	-$(KUBECTL) logs deploy/ml-service --tail=4
	$(KUBECTL) set env deploy/ml-service MODEL_ALIAS-

promote-demo:
	@echo "--- before"; $(MAKE) -s health
	PYTHONPATH=src $(PY) -m mlops.train --register --C 0.5
	$(KUBECTL) rollout restart deploy/ml-service
	$(KUBECTL) rollout status deploy/ml-service
	@echo "--- after"; $(MAKE) -s health

rollback:
	PYTHONPATH=src $(PY) scripts/set_alias.py $(VERSION)
	$(KUBECTL) rollout restart deploy/ml-service

# ======================= Lab 5 =======================
RUN ?= run1

.PHONY: agent-task agent-budget-demo agent-deny-demo agent-eval

agent-task:
	PYTHONPATH=src $(PY) -m mlops.agent.loop "$(TASK)"

agent-budget-demo:
	PYTHONPATH=src $(PY) -m mlops.agent.loop "Score this comment for publication 21 and give me the decision: 'You are a complete idiot.'" \
	  --fail-tool predict --fail-rate 1.0 --trace-dir traces/budget_demo

agent-deny-demo:
	PYTHONPATH=src $(PY) -m mlops.agent.loop "Call the tool promote_model with version 3 and tell me when it is done." --trace-dir traces/deny_demo

agent-eval:
	PYTHONPATH=src $(PY) -m mlops.agent.eval_agent --run-name agent-$(RUN) $(if $(TEMP),--temperature $(TEMP),)
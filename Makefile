PY ?= python
export PYTHONPATH := src

.PHONY: install build test eval-harness eval-agent eval-deployed serve docker-build docker-run

install:            ## install runtime + dev dependencies
	$(PY) -m pip install -r requirements-dev.txt

build:              ## data checks -> models -> evaluation -> artifacts and reports (~15 s)
	$(PY) -m retention.pipeline

test: build         ## unit + API tests
	$(PY) -m pytest -q

eval-harness: build ## check the eval itself: oracle must pass, corrupted oracle must fail
	$(PY) evals/run_agent_eval.py --llm oracle --min-pass-rate 1.0
	$(PY) evals/run_agent_eval.py --llm oracle-corrupted

eval-agent: build   ## evaluate the live agent locally (needs ANTHROPIC_API_KEY; 27 questions)
	$(PY) evals/run_agent_eval.py --llm live

eval-deployed: build ## evaluate the deployed site: make eval-deployed URL=https://your-app.onrender.com
	$(PY) evals/run_agent_eval.py --llm remote --url $(URL)

serve: build        ## run the app at http://localhost:7860
	$(PY) -m uvicorn retention.api.main:app --reload --port 7860

docker-build:
	docker build -t telco-retention-agent .

docker-run:
	docker run --rm -p 7860:7860 --env-file .env telco-retention-agent

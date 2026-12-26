.PHONY: help install dev-install lint format test data features train-retrieval train-ranker \
        export-embeddings index export-serving register-models serve docker-build docker-up docker-down k8s-apply drift ab-test clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime dependencies
	pip install -r requirements.txt && pip install -e .

dev-install: ## Install dev dependencies + pre-commit
	pip install -r requirements-dev.txt && pip install -e . && pre-commit install

lint: ## Run ruff + mypy
	ruff check src tests
	mypy src

format: ## Auto-format with black + ruff
	black src tests
	ruff check --fix src tests

test: ## Run the test suite
	pytest

data: ## Download & preprocess MovieLens-25M
	python -m recsys.data.download
	python -m recsys.data.preprocess

features: ## Run distributed Spark feature engineering
	python -m recsys.data.spark_features

train-retrieval: ## Train the two-tower retrieval model
	python -m recsys.training.train_retrieval

train-ranker: ## Train the XGBoost re-ranking model
	python -m recsys.training.train_ranker

export-embeddings: ## Export catalog and validation vectors
	python -m recsys.retrieval.export_embeddings

index: ## Build the ANN retrieval index from exported vectors
	python -m recsys.retrieval.build_index

export-serving: ## Export static serving state and artifact manifest
	python -m recsys.serving.export_state

register-models: ## Register the verified retrieval and ranker serving artifacts
	python -m recsys.serving.register_models

serve: ## Start the FastAPI inference service
	uvicorn recsys.serving.app:app --host 0.0.0.0 --port 8080

drift: ## Run Evidently drift report
	python -m recsys.monitoring.drift

ab-test: ## Demonstrate A/B test analysis on synthetic samples
	python -m recsys.evaluation.ab_test

docker-build: ## Build the serving image
	docker build -t recsys-serving:latest .

docker-up: ## Start full stack (API, MLflow, Prometheus, Grafana)
	docker compose up -d

docker-down: ## Tear down the stack
	docker compose down

k8s-apply: ## Apply Kubernetes manifests
	kubectl apply -f k8s/

clean: ## Remove caches and build artifacts
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

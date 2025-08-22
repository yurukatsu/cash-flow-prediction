up:
	docker compose up -d
down:
	docker compose down
build:
	docker compose build --no-cache
mlflow-ui:
	@echo "Open http://localhost:$${MLFLOW_PORT:-5000}"
minio-ui:
	@echo "Open http://localhost:$${MINIO_CONSOLE_PORT:-9001}"

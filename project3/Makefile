# Makefile — Cookiecutter Data Science Automation for Project 3 (MC896 PLN 2026.2)

.PHONY: data models benchmark webapp slides test all

data:
	python src/data_loader_duckdb.py

models:
	python src/lora_trainer_re.py

benchmark:
	python src/benchmark_suite_p3.py

webapp:
	python src/build_webapp_and_slides.py

serve:
	python -m uvicorn project3.src.api_server:app --host 127.0.0.1 --port 8000

test:
	python -m pytest tests/ -v

all: data models benchmark webapp test

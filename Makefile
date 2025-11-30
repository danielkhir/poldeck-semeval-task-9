train:
	python src/main.py

format:
	ruff check --select I --fix && \
	ruff format
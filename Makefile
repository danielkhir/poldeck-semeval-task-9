train:
	python polardet/finetune/main.py

prompt:
	python polardet/prompt/main.py

vote:
	python polardet/voting.py

format:
	ruff check --select I --fix && \
	ruff format
.PHONY: install clean test lint format run

# Variables
VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

# Install dependencies
install:
	python -m venv $(VENV)
	$(PIP) install -r requirements.txt

# Clean up
clean:
	rm -rf $(VENV)
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

# Run tests
test:
	$(PYTHON) -m pytest

# Lint code
lint:
	$(PYTHON) -m flake8 .
	$(PYTHON) -m mypy .

# Format code
format:
	$(PYTHON) -m black .
	$(PYTHON) -m isort .

# Run main application
run:
	$(PYTHON) main.py

# Development setup
dev: install
	$(PIP) install black isort flake8 mypy pytest

# Update dependencies
update:
	$(PIP) install -r requirements.txt --upgrade
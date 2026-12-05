PYTHON ?= python3

.PHONY: test demo degraded serve

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src $(PYTHON) -m lease_rag_broker.cli demo

degraded:
	PYTHONPATH=src $(PYTHON) -m lease_rag_broker.cli degraded

serve:
	PYTHONPATH=src $(PYTHON) -m lease_rag_broker.server --host 127.0.0.1 --port 8000

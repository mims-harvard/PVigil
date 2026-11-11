.PHONY: help install install-train lint check smoke clean

help:
	@echo "install        install the package (inference + tools only)"
	@echo "install-train  install with the training stack (verl, torch, ray)"
	@echo "lint           ruff"
	@echo "check          the release hygiene checks: no absolute paths, no"
	@echo "               credentials, imports resolve, configs parse"
	@echo "smoke          import every module with verl/ray stubbed; needs no"
	@echo "               GPU and no running services"

install:        ; pip install -e .
install-train:  ; pip install -e ".[train,eval]"
lint:           ; ruff check src/
check:          ; @bash tools/check_release.sh
smoke:          ; @python3 tests/smoke_imports.py
clean:          ; find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true

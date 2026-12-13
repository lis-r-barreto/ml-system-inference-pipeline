"""CLI entrypoint for Banking GitFlow governance checks and PR promotion planning."""

from __future__ import annotations

from financial_training_pipeline.governance.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())

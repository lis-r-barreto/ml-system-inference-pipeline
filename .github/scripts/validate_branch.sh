#!/usr/bin/env bash
set -euo pipefail

HEAD_BRANCH="${1:?branch name is required}"

case "$HEAD_BRANCH" in
  develop|main)
    uv run python -m financial_inference_pipeline.governance.cli validate-branch --branch "$HEAD_BRANCH" --allow-protected
    ;;
  release/v*)
    uv run python -m financial_inference_pipeline.governance.cli validate-branch --branch "$HEAD_BRANCH" --allow-release
    ;;
  *)
    uv run python -m financial_inference_pipeline.governance.cli validate-branch --branch "$HEAD_BRANCH"
    ;;
esac

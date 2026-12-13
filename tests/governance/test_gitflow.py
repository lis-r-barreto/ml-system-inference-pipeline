"""Governance tests for Banking GitFlow rules and CLI in ml-system-inference-pipeline."""

from __future__ import annotations

from financial_inference_pipeline.governance.cli import main as governance_cli_main
from financial_inference_pipeline.governance.gitflow import (
    validate_branch_name,
    validate_commit_messages,
)


def test_gitflow_branch_rules() -> None:
    assert validate_branch_name("feature/migrate-inference-pipeline").valid is True
    assert validate_branch_name("main").valid is False
    assert validate_branch_name("main", allow_protected=True).valid is True
    assert validate_branch_name("develop", allow_protected=True).valid is True
    assert validate_branch_name("hotfix/urgent").valid is False


def test_gitflow_commit_validation_and_cli() -> None:
    parsed = validate_commit_messages(["feat(api): add prometheus metrics endpoint"])
    assert len(parsed) == 1
    assert parsed[0].commit_type == "feat"
    assert parsed[0].scope == "api"

    exit_code = governance_cli_main(
        ["validate-branch", "--branch", "feature/migrate-inference-pipeline"]
    )
    assert exit_code == 0

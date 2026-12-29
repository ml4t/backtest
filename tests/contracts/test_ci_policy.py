"""Exercise Backtest-specific routing using real changes in a Git repository."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[2]
_ROUTER = _ROOT / "validation" / "ci_scope.py"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def _write(root: Path, path: str, value: str) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(value, encoding="utf-8")


def _commit(root: Path) -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "fixture")
    return _git(root, "rev-parse", "HEAD")


def _scope(root: Path, base: str) -> dict[str, str]:
    output = root.parent / "scope-output"
    output.unlink(missing_ok=True)
    subprocess.run(
        [sys.executable, str(_ROUTER), "--base", base],
        cwd=root,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    return dict(line.split("=") for line in output.read_text().splitlines())


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "CI routing test")
    _git(root, "config", "user.email", "ci@example.invalid")
    _write(root, "README.md", "# Backtest\n")
    _write(root, "src/ml4t/backtest/config.py", "CONFIG = 1\n")
    _write(root, "src/ml4t/backtest/engine.py", "VALUE = 1\n")
    return root, _commit(root)


def test_prose_change_does_not_select_native_or_behavior_checks(history: tuple[Path, str]) -> None:
    root, base = history
    _write(root, "README.md", "# Backtest guide\n")
    _commit(root)
    assert _scope(root, base) == {
        "platform_risk": "false",
        "behavior": "false",
        "successor": "false",
    }


@pytest.mark.parametrize(
    "path",
    [
        "examples/rules_workflow.py",
        "tests/validation/test_installed_rules_workflow.py",
        "validation/rules-workflow-requirements.txt",
    ],
)
def test_standalone_rules_changes_run_the_installed_workflow(history, path):
    root, base = history
    _write(root, path, "# changed\n")
    _commit(root)
    assert _scope(root, base)["successor"] == "true"


def test_engine_change_selects_behavior_and_integration_without_native_os(
    history: tuple[Path, str],
) -> None:
    root, base = history
    _write(root, "src/ml4t/backtest/engine.py", "VALUE = 2\n")
    _commit(root)
    assert _scope(root, base) == {
        "platform_risk": "false",
        "behavior": "true",
        "successor": "true",
    }


def test_renaming_platform_sensitive_source_into_docs_cannot_skip_checks(
    history: tuple[Path, str],
) -> None:
    root, base = history
    (root / "docs").mkdir()
    _git(root, "mv", "src/ml4t/backtest/config.py", "docs/config.md")
    _commit(root)
    assert _scope(root, base) == {
        "platform_risk": "true",
        "behavior": "true",
        "successor": "true",
    }


def test_missing_event_base_selects_every_specialized_check(history: tuple[Path, str]) -> None:
    root, _ = history
    assert _scope(root, "0" * 40) == {
        "platform_risk": "true",
        "behavior": "true",
        "successor": "true",
    }
    assert _scope(root, "f" * 40) == {
        "platform_risk": "true",
        "behavior": "true",
        "successor": "true",
    }


def _lock(docutils: str, numpy: str) -> str:
    return f"""
version = 1

[[package]]
name = "ml4t-backtest"
source = {{ editable = "." }}
dependencies = [{{name = "numpy"}}]

[[package]]
name = "docutils"
version = "{docutils}"
source = {{registry = "https://pypi.org/simple"}}
wheels = [{{url = "https://example.invalid/docutils-{docutils}-py3-none-any.whl"}}]

[[package]]
name = "numpy"
version = "{numpy}"
source = {{registry = "https://pypi.org/simple"}}
wheels = [{{url = "https://example.invalid/numpy-{numpy}-cp314-cp314-win_amd64.whl"}}]
"""


def test_pure_development_lock_update_does_not_require_mac_or_behavior(
    history: tuple[Path, str],
) -> None:
    root, _ = history
    _write(root, "uv.lock", _lock("0.23", "2.5.4"))
    base = _commit(root)
    _write(root, "uv.lock", _lock("0.23.2", "2.5.4"))
    _commit(root)
    assert _scope(root, base) == {
        "platform_risk": "false",
        "behavior": "false",
        "successor": "false",
    }


def test_native_runtime_lock_update_selects_platforms_and_behavior(
    history: tuple[Path, str],
) -> None:
    root, _ = history
    _write(root, "uv.lock", _lock("0.23.2", "2.5.4"))
    base = _commit(root)
    _write(root, "uv.lock", _lock("0.23.2", "2.5.5"))
    _commit(root)
    assert _scope(root, base) == {
        "platform_risk": "true",
        "behavior": "true",
        "successor": "true",
    }


def test_ci_decision_cannot_omit_a_workflow_job() -> None:
    import yaml

    workflow = yaml.load(
        (_ROOT / ".github" / "workflows" / "ci.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(workflow["on"]["pull_request"]) == {"branches"}
    assert set(workflow["on"]["push"]) == {"branches"}
    jobs = workflow["jobs"]
    decision = jobs["decision"]
    assert decision["name"] == "CI decision"
    assert decision["if"] == "always()"
    assert set(decision["needs"]) == set(jobs) - {"decision"}
    assert jobs["documentation"]["uses"] == "./.github/workflows/docs.yml"


def test_expensive_ecosystem_and_successor_matrices_are_not_unconditional_pr_work() -> None:
    import yaml

    workflows = _ROOT / ".github" / "workflows"
    ecosystem = yaml.load((workflows / "ecosystem.yml").read_text(), Loader=yaml.BaseLoader)
    successor = yaml.load(
        (workflows / "successor-integration.yml").read_text(), Loader=yaml.BaseLoader
    )
    assert set(ecosystem["on"]) == {"schedule", "workflow_dispatch"}
    assert ecosystem["jobs"]["qualification"]["with"]["profile"] == "weekly"
    assert set(successor["on"]) == {"schedule", "workflow_dispatch", "workflow_call"}
    for workflow in (ecosystem, successor):
        minute, _, _, _, day = workflow["on"]["schedule"][0]["cron"].split()
        assert (minute, day) == ("23", "4")


def test_successor_uses_the_actual_ci_wheel_and_requires_the_installed_matrix() -> None:
    import yaml

    workflows = _ROOT / ".github" / "workflows"
    ci = yaml.load((workflows / "ci.yml").read_text(), Loader=yaml.BaseLoader)
    successor = yaml.load(
        (workflows / "successor-integration.yml").read_text(), Loader=yaml.BaseLoader
    )
    caller = ci["jobs"]["successor"]
    assert set(caller["needs"]) == {"classify", "build"}
    # Actions otherwise applies success() to all ancestors, including skipped parity.
    assert "!cancelled()" in caller["if"]
    assert "needs.classify.result == 'success'" in caller["if"]
    assert "needs.build.result == 'success'" in caller["if"]
    assert "wheel-artifact" in ci["jobs"]["successor"]["with"]
    jobs = successor["jobs"]
    assert jobs["prepare-wheel"]["if"] == "inputs.wheel-artifact == ''"
    assert jobs["gate"]["if"] == "always()"
    assert set(jobs["gate"]["needs"]) == {"prepare-wheel", "installed"}
    installed_commands = "\n".join(step.get("run", "") for step in jobs["installed"]["steps"])
    assert "uv build" not in installed_commands
    assert "uv pip install" in installed_commands

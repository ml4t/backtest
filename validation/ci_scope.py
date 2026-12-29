"""Select Backtest-specific checks from the trusted CI commit range."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

_SHA = re.compile(r"[0-9a-f]{40}")
_PACKAGE = "ml4t-backtest"
_PLATFORM_MODULES = {
    "config.py",
    "datafeed.py",
    "export.py",
    "result.py",
    "_history_source.py",
    "_input_provenance.py",
}
_PLATFORM_PREFIXES = (
    "src/ml4t/backtest/compat/",
    "src/ml4t/backtest/_validation/",
    "src/ml4t/backtest/example_data/",
    "validation/environments/",
)
_BEHAVIOR_PREFIXES = (
    "src/",
    "tests/benchmark/",
    "validation/common/",
    "validation/frameworks/",
    "validation/native/",
    "validation/scenarios/",
    "validation/environments/",
    "validation/real_strategy_",
    "validation/performance_",
)
_SUCCESSOR_PREFIXES = (
    "src/",
    "tests/test_runtime_",
    "tests/test_zipline_",
    "tests/test_data_",
    "tests/test_dated_futures_",
    "tests/test_history_",
    "tests/test_prepared_",
    "tests/accounting/",
    "examples/offline_migration.py",
    "examples/continuous_futures_migration.py",
)
_SUCCESSOR_FILES = {
    "tests/test_input_snapshot_workflow.py",
    "tests/test_migration_inputs.py",
    "examples/rules_workflow.py",
    "tests/validation/test_installed_rules_workflow.py",
    "validation/rules-workflow-requirements.txt",
    "tests/test_offline_migration.py",
    "tests/test_corporate_actions.py",
    "tests/test_futures_variation.py",
    "tests/test_futures_lifecycle.py",
    "tests/test_capital_flows.py",
    "tests/test_native_account_views.py",
    "tests/test_partial_close_accounting.py",
    "tests/property/test_accounting_invariants.py",
    "validation/successor-integration-requirements.txt",
    ".github/workflows/successor-integration.yml",
}


@dataclass(frozen=True)
class Scope:
    platform_risk: bool
    behavior: bool
    successor: bool


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)


def _packages(lock: dict) -> dict[str, list[dict]]:
    packages: dict[str, list[dict]] = {}
    for package in lock["package"]:
        packages.setdefault(package["name"], []).append(package)
    return packages


def _behavior_dependencies(packages: dict[str, list[dict]]) -> set[str]:
    project = packages[_PACKAGE][0]
    dependencies = list(project["dependencies"])
    for extra in ("advanced", "comparison", "viz"):
        dependencies.extend(project.get("optional-dependencies", {}).get(extra, []))
    pending = {dependency["name"] for dependency in dependencies} | {"ml4t-diagnostic"}
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        for package in packages.get(name, []):
            pending.update(dependency["name"] for dependency in package.get("dependencies", []))
    return visited


def _pure_wheel_update(before: list[dict], after: list[dict]) -> bool:
    if len(before) != 1 or len(after) != 1:
        return False
    for package in (before[0], after[0]):
        wheels = package.get("wheels", [])
        if not wheels or any(not wheel["url"].endswith("-none-any.whl") for wheel in wheels):
            return False
    artifact_fields = {"version", "wheels", "sdist"}
    return {k: v for k, v in after[0].items() if k not in artifact_fields} == {
        k: v for k, v in before[0].items() if k not in artifact_fields
    }


def _lock_scope(root: Path, base: str, head: str) -> tuple[bool, bool]:
    before = tomllib.loads(_git(root, "show", f"{base}:uv.lock").decode())
    after = tomllib.loads(_git(root, "show", f"{head}:uv.lock").decode())
    if {k: v for k, v in before.items() if k != "package"} != {
        k: v for k, v in after.items() if k != "package"
    }:
        return True, True
    old, new = _packages(before), _packages(after)
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    platform = any(not _pure_wheel_update(old.get(name, []), new.get(name, [])) for name in changed)
    relevant = _behavior_dependencies(old) | _behavior_dependencies(new) | {_PACKAGE}
    return platform, bool(changed & relevant)


def classify(root: Path, base: str, head: str = "HEAD") -> Scope:
    """An unavailable or unrecognizable range selects every specialized check."""
    if not _SHA.fullmatch(base) or base == "0" * 40:
        return Scope(True, True, True)
    try:
        # Disabling rename detection includes both sides of every rename or move.
        raw = _git(root, "diff", "--no-renames", "--name-only", "-z", base, head, "--")
        paths = set(os.fsdecode(raw).split("\0")) - {""}
        platform = any(
            path
            in {
                "pyproject.toml",
                ".gitattributes",
                "Cargo.toml",
                "Cargo.lock",
                "validation/successor-integration-requirements.txt",
            }
            or path.startswith(_PLATFORM_PREFIXES)
            or path.removeprefix("src/ml4t/backtest/") in _PLATFORM_MODULES
            or Path(path).suffix
            in {".rs", ".c", ".cpp", ".h", ".pyx", ".so", ".pyd", ".dll", ".dylib"}
            for path in paths
        )
        behavior = any(
            path.startswith(_BEHAVIOR_PREFIXES)
            or path == "pyproject.toml"
            or path.startswith("validation/run_")
            or path.startswith("validation/framework_")
            or path == "validation/build_framework_env.py"
            or path.startswith("validation/capture_")
            or path.startswith("validation/reference_")
            or path.startswith("validation/real_reference_")
            or path == "tests/contracts/test_cross_engine_contracts.py"
            for path in paths
        )
        successor = any(
            path == "pyproject.toml"
            or path.startswith(_SUCCESSOR_PREFIXES)
            or path in _SUCCESSOR_FILES
            for path in paths
        )
        if "uv.lock" in paths:
            lock_platform, lock_behavior = _lock_scope(root, base, head)
            platform |= lock_platform
            behavior |= lock_behavior
            successor |= lock_behavior
        return Scope(platform, behavior, successor)
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, IndexError):
        return Scope(True, True, True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    scope = Scope(True, True, True) if args.full else classify(Path.cwd(), args.base)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        for name in ("platform_risk", "behavior", "successor"):
            value = str(getattr(scope, name)).lower()
            print(f"{name}={value}", file=output)


if __name__ == "__main__":
    main()

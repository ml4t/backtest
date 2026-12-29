#!/usr/bin/env python3
"""Produce the retained real-strategy output tree that the comparator reads.

``real_strategy_evidence.py`` compares ``<root>/<case_study>/<framework>`` against
``<root>/<case_study>/ml4t_<framework>`` but does not produce either, and nothing else in
``validation/`` did: the one place that invokes every side correctly is
``real_strategy_benchmark._measure_side``, which writes into a ``TemporaryDirectory`` because
it only wants the timings. This runs the same invocations once per side into a durable tree,
so the evidence can be rebuilt after an engine source change instead of by hand.

    uv run python validation/build_real_strategy_evidence.py \
      --bundle-root PATH/TO/CONTENT_ADDRESSED_BUNDLES \
      --evidence-root PATH/TO/REAL_STRATEGY_OUTPUTS

Timings are not collected here. One run per side is enough for the comparator and is the wrong
sample for a published measurement; ``real_strategy_benchmark.py`` remains the only thing that
reports engine time, and it needs an unloaded machine.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

VALIDATION_DIR = Path(__file__).resolve().parent
if str(VALIDATION_DIR) not in sys.path:
    sys.path.insert(0, str(VALIDATION_DIR))

from real_strategy_benchmark import (  # noqa: E402, I001
    BUNDLES,
    PROFILES,
    PROJECT_ROOT,
    report_failures as timing_failures,
    VALIDATION_DIR as _BENCHMARK_VALIDATION_DIR,
    _command,
    _run_once,
)

from common.provenance import _sha256_bytes  # noqa: E402
from real_strategy_evidence import _json_digest, _sha256, report_failures  # noqa: E402

# Bundle IDs address the original in-memory frames. Pin the actual serialized
# files separately so a rewritten spec and locally updated hashes cannot pass.
INPUT_MANIFESTS = {
    "etfs": "9a00b494104669c2eb1ac73e0732e8ed6611d865910e436f2b0c7dcb10e76e9d",
    "cme_futures": "1c3598f8bd45eeba09a800adac2c79adc9f228fec5bf927c9e277315b66cc745",
    "crypto_perps_funding": "671da2675beac566aad9135beee390305b8aeba62215600c8c4de53b03622002",
    "fx_pairs": "bbb305b1beae015a0f2265555dd2ebc33957a4fa05a72146ff3f46b7747ecfd0",
    "us_equities_panel": "41335ebf36d94d2f7024ef0e23f398057d1e817086598d657e62f7e490d5a28a",
}

APPLICABILITY_PATH = VALIDATION_DIR / "real_strategy_applicability.toml"
# The benchmark resolves its own VALIDATION_DIR independently. If the two ever
# disagree this script would enumerate one applicability file and shell out with
# paths derived from another, so tie them together here rather than trusting that
# two `Path(__file__)` expressions in the same directory stay in agreement.
assert _BENCHMARK_VALIDATION_DIR == VALIDATION_DIR


def required_pairs() -> list[tuple[str, str]]:
    applicability = tomllib.loads(APPLICABILITY_PATH.read_text(encoding="utf-8"))
    return [
        (pair["case_study"], pair["framework"])
        for pair in applicability["pair"]
        if pair["status"] == "required"
    ]


def _verify_files(directory: Path, expected: str) -> dict[str, Any]:
    raw = (directory / "manifest.json").read_bytes()
    if _sha256_bytes(raw) != expected:
        raise ValueError(f"Unrecognized manifest in {directory}")
    manifest = json.loads(raw)
    files = manifest["files"]
    if {entry.name for entry in directory.iterdir()} != {"manifest.json", *files}:
        raise ValueError(f"Unexpected file set in {directory}")
    for name, identity in files.items():
        if _sha256(directory / name) != identity["sha256"]:
            raise ValueError(f"Changed evidence file: {directory / name}")
    return manifest


def verify_retained(*, bundle_root: Path, evidence_root: Path) -> int:
    """Verify the complete accepted cohort without running engines or writing reports."""
    untracked = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--others",
            "--",
            "src/ml4t/backtest/*.py",
            ":(exclude)src/ml4t/backtest/_version.py",
        ],
        cwd=PROJECT_ROOT,
    )
    if untracked:
        raise ValueError(f"Untracked engine source: {untracked.decode().strip()}")
    correctness = json.loads((VALIDATION_DIR / "REAL_STRATEGY_RESULTS.json").read_bytes())
    timing = json.loads((VALIDATION_DIR / "REAL_STRATEGY_PERFORMANCE.json").read_bytes())
    failures = report_failures(correctness) + timing_failures(timing, correctness)
    if failures:
        raise ValueError("\n".join(failures))

    for case, digest in BUNDLES.items():
        manifest = _verify_files(bundle_root / case / digest, INPUT_MANIFESTS[case])
        if manifest["bundle_sha256"] != digest:
            raise ValueError(f"Bundle identity changed for {case}")

    records = {(row["case_study"], row["framework"]): row for row in correctness["records"]}
    pairs = required_pairs()
    # Report a stable identity for all payloads, separate from volatile run metadata.
    payloads = {}
    for case, framework in pairs:
        hashes = records[case, framework]["evidence"]
        native = _verify_files(
            evidence_root / case / framework, hashes["framework_manifest_sha256"]
        )
        output = _verify_files(
            evidence_root / case / f"ml4t_{framework}", hashes["ml4t_manifest_sha256"]
        )
        payloads[f"{case}/{framework}"] = native["files"]
        payloads[f"{case}/ml4t_{framework}"] = output["files"]
        _, flags = PROFILES[case, framework]
        if "--execution-specs" in flags:
            specs = PROJECT_ROOT / flags[flags.index("--execution-specs") + 1]
            if _sha256(specs) != output["execution_specs_sha256"]:
                raise ValueError(f"Changed execution specs: {specs}")
    print(f"Verified {len(payloads)} retained sides for {len(pairs)} pairs")
    print(f"Output files SHA-256: {_json_digest(payloads)}")
    return 0


def build(*, bundle_root: Path, evidence_root: Path) -> int:
    pairs = required_pairs()
    for case, framework in pairs:
        for name in (framework, f"ml4t_{framework}"):
            path = evidence_root / case / name
            if path.exists():
                raise FileExistsError(f"{path} exists. Use --verify-retained or a fresh root.")
    for index, (case_study, framework) in enumerate(pairs, start=1):
        bundle = bundle_root / case_study / BUNDLES[case_study]
        if not bundle.is_dir():
            raise FileNotFoundError(f"Bundle missing for {case_study}: {bundle}")
        for side, directory in (
            ("framework", evidence_root / case_study / framework),
            ("ml4t", evidence_root / case_study / f"ml4t_{framework}"),
        ):
            directory.parent.mkdir(parents=True, exist_ok=True)
            command = _command(
                side=side,
                case_study=case_study,
                framework=framework,
                bundle=bundle,
                output=directory,
            )
            engine_seconds, identity = _run_once(command, directory)
            print(
                f"{index}/{len(pairs)} {case_study}/{framework}/{side}: "
                f"{engine_seconds:.6f}s engine time -> {directory}",
                flush=True,
            )
            if "equity.parquet" not in identity or "fills.parquet" not in identity:
                raise RuntimeError(
                    f"{case_study}/{framework}/{side} retained {sorted(identity)}; the "
                    "comparator needs equity.parquet and fills.parquet"
                )
    print(f"Wrote {2 * len(pairs)} sides for {len(pairs)} pairs under {evidence_root}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument(
        "--verify-retained",
        action="store_true",
        help="Check the accepted inputs, reports and outputs in place without replaying engines.",
    )
    args = parser.parse_args()
    for command in (
        ["validation/generate_compatibility_snapshot.py"],
        ["-m", "pytest", "-q", "--no-cov", "tests/contracts/test_broker_state_ownership.py"],
    ):
        subprocess.run([sys.executable, *command], cwd=PROJECT_ROOT, check=True)
    action = verify_retained if args.verify_retained else build
    return action(
        bundle_root=args.bundle_root.resolve(),
        evidence_root=args.evidence_root.resolve(),
    )


if __name__ == "__main__":
    raise SystemExit(main())

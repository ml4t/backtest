#!/usr/bin/env bash
# A finding is a successful scan. A scanner error or missing report is not.
set -euo pipefail

requirements=$1
report=$2
if [[ -e "$report" ]]; then
  echo "Refusing to reuse an existing audit report: $report" >&2
  exit 2
fi
# uv already resolved and hashed the profile. Direct auditing also includes
# bootstrap packages (such as setuptools) that pip's temporary environment omits.
status=0
uvx --python "$PYTHON_VERSION" --from "pip-audit==$PIP_AUDIT_VERSION" pip-audit \
  --requirement "$requirements" --require-hashes --strict --disable-pip \
  --format json --output "$report" || status=$?
if (( status > 1 )) || [[ ! -s "$report" ]]; then
  echo "Dependency scan failed for $requirements (exit $status) or did not produce a report" >&2
  exit 2
fi

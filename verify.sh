#!/usr/bin/env bash
set -euo pipefail
make -s sov_guard
if command -v taskset >/dev/null 2>&1; then
    taskset -c 1 ./sov_guard sov_guard_report.json sov_guard_report.csv || ./sov_guard sov_guard_report.json sov_guard_report.csv
else
    ./sov_guard sov_guard_report.json sov_guard_report.csv
fi
cat sov_guard_report.json

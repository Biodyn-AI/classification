#!/bin/bash
set -eo pipefail
sha256sum -c inputs.sha256
sha256sum *.py extension.md *.pt run.sh inputs.sha256 > locked.sha256
for stage in standard calibrate fixed fold; do
    python -u fair.py "$stage" 2>&1 |tee "$stage.log"
done
sha256sum standard.npz fold.npz recent_fixed.npz recent_cuts.json > outputs.sha256

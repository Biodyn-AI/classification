#!/bin/bash
set -eo pipefail
sha256sum purchase_plan.md run_purchase.sh acquisition_net.py acquisition_controls.py purchase.py acquire_*.pt > purchase.sha256
for stage in main20 hard20 dino20 main50 main10; do
    python -u purchase.py "$stage" 2>&1 | tee "buy_$stage".log
done
sha256sum buy_*.npz > purchases.sha256

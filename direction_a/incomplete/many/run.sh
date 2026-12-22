#!/bin/bash
set -eo pipefail
test "$(ls many_*.pt | wc -l)" = 21
sha256sum plan.md run.sh networks.py train_many.py more_ref.py evaluate.py controls.py oslo.py rivals.py \
    *_data.py many_*.pt short_*.pt *.json > protocol.sha256
sha256sum {short,wide,adversarial,tiny,nabirds,patents,products,berlin,places,ledgar,dbpedia,cifarfs,fc100,mini}.npz > caches.sha256
for stage in main20 dino20 hard20 main50 main10 main30 prior20 main5; do
    python -u evaluate.py "$stage" 2>&1 | tee "$stage".log
done
sha256sum main*.npz prior20.npz hard20.npz dino20.npz > outcomes.sha256

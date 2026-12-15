#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
cd "$VLA_ROOT"
test -s manifests/project.ok
test -s manifests/deps.ok
mkdir -p work cache/{hf,numba,mpl,torch} manifests
if ! test -L work/12_difficulty_survey; then
    ln -s "$VLA_FOLLOW/12_difficulty_survey" work/12_difficulty_survey
fi
test "$(readlink -f work/12_difficulty_survey)" = "$VLA_FOLLOW/12_difficulty_survey"
if ! test -f manifests/work.ok; then
    mkdir -p "$VLA_STAGE"/{logs,compiled}
    rsync -a --ignore-existing --exclude='/go.sh' "$VLA_FOLLOW/13_credit/" "$VLA_STAGE/"
    install -m 700 hpc/go.sh "$VLA_STAGE/go.sh"
    (cd "$VLA_STAGE"; sed -n 's|  reports/minerva_option2_followup/13_credit/|  |p' "$VLA_ROOT/incoming/project.files.sha256" | grep -v '  go.sh$' | sha256sum --check --quiet -)
    printf 'Independent stage 13 copy checked. Only go.sh uses the HPC version.\n' > manifests/work.ok
fi
bash -n "$VLA_STAGE/go.sh"
test -r "$MINERVA_WEIGHTS/model.safetensors"
test -d "$MINERVA_RUNTIME/libero/hf-libero-0.1.4/libero/libero/assets"
test -e "$LIBERO_CONFIG_PATH/config.yaml"
echo "Working stage ready at $VLA_STAGE"

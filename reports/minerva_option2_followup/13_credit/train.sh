#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/learner.lock
flock -n 9
bash go.sh learner.py >>logs/learner.log 2>&1
tail -3 logs/learner.log

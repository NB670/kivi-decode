#!/bin/bash
# Push the local working tree to ICE (the repo on ICE is where jobs run). Logs and results come back with pull.
set -e
cd "$(dirname "$0")/.."
case "$1" in
  push) rsync -a --exclude .git --exclude .superpowers --exclude logs --exclude results ./ login-ice.pace.gatech.edu:scratch/attention_exp/ ;;
  pull) rsync -a login-ice.pace.gatech.edu:scratch/attention_exp/logs/ logs/ && rsync -a login-ice.pace.gatech.edu:scratch/attention_exp/results/ results/ ;;
  *) echo "usage: sync.sh push|pull"; exit 2 ;;
esac

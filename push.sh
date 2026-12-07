#!/usr/bin/env bash
# Run from inside this folder. Create an EMPTY repo named build-gpt-from-scratch
# at https://github.com/new first (no README/license/.gitignore).
set -e
git init -b main
git add .
git commit -m "Add character-level GPT from scratch (notebook + script)"
git remote add origin https://github.com/MockingJ4y/build-gpt-from-scratch.git
git push -u origin main

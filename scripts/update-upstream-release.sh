#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! git remote get-url upstream >/dev/null 2>&1; then
  git remote add upstream https://github.com/silicolab/silicolab.git
fi

git fetch upstream
git switch -C upstream-main upstream/main

source "$HOME/.cargo/env"
cargo build --release

echo "Built target/release/silicolab from $(git rev-parse --short HEAD)"

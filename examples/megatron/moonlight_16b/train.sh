#!/usr/bin/env bash
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec bash "$recipe_dir/../train.sh" "$recipe_dir" "$@"

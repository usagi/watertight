#!/bin/sh
# Checks all STL files below a directory in parallel: run.sh DIRECTORY > results.tsv
# Every file gets its own process with a time limit.
cd "$(dirname "$0")" || exit 1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-../../target/lab}"
cargo build --release --quiet || exit 1
export CHECK="$CARGO_TARGET_DIR/release/mesh-check"
find "$1" -iname '*.stl' -type f | sort | xargs -d '\n' -P "${JOBS:-12}" -I{} sh -c '
  out=$(timeout "${LIMIT:-60}" "$CHECK" "$1" 2>/dev/null); code=$?
  printf "%s\n" "$out" | sed "/^$/d"
  [ $code -eq 0 ] || printf "%s\t0\tTIMEOUT OR CRASH %s\t\n" "$(basename "$1" .stl)" $code' _ {} | sort -n

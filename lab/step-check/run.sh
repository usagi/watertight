#!/bin/sh
# Checks all STEP files below a directory in parallel: run.sh DIRECTORY > results.tsv
# Every file gets its own process with a time limit.
cd "$(dirname "$0")" || exit 1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-../../target/lab}"
cargo build --release --quiet || exit 1
export CHECK="$CARGO_TARGET_DIR/release/step-check"
find "$1" -iname '*.st*p' -type f | sort | xargs -d '\n' -P "${JOBS:-12}" -I{} sh -c '
  out=$(timeout "${LIMIT:-20}" "$CHECK" "$1" 2>/dev/null); code=$?
  printf "%s\n" "$out" | sed "/^$/d"
  [ $code -eq 0 ] || printf "%s\t-\tTIMEOUT OR CRASH %s\t\n" "$(basename "$1")" $code' _ {} | sort

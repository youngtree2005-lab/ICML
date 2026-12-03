#!/bin/bash
set -eu
root=$1
prereqs=$2
shift 2
for name in $prereqs; do
  for ((n=0;n<900;n++)); do
    if [[ -s "$root/jobs/$name.exit" ]]; then break; fi
    sleep 4
  done
  if [[ "$(cat "$root/jobs/$name.exit" 2>/dev/null)" != 0 ]]; then
    echo "dependency $name not successful"
    exit 20
  fi
done
exec "$@"

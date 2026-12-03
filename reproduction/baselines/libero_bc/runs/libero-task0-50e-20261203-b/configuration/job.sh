#!/usr/bin/env bash
set -uo pipefail
umask 077
R="$1"; name="$2"; shift 2
cd "$R" || exit 1
exec 9>"$R/jobs/$name.lock"
flock -n 9 || exit 75
date -u +%FT%TZ > "$R/jobs/$name.started"
echo "$$" > "$R/jobs/$name.pid"
"$@"
result=$?
printf '%s\n' "$result" > "$R/jobs/$name.exit.tmp"
mv -f "$R/jobs/$name.exit.tmp" "$R/jobs/$name.exit"
date -u +%FT%TZ > "$R/jobs/$name.finished"
exit "$result"

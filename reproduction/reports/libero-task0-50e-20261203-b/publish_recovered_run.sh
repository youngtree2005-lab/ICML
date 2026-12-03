#!/usr/bin/env bash
# Seal verified records on durable storage; optional push uses the caller's approved repository authentication.
set -euo pipefail
mode=$1
run=$2
archive=$3
snapshots=$4
id=$(basename "$run")
repo="$run/publication"
branch="reproduction/$id"
parent=2fe81b079177e9831761d1177fe9f5dbe67fa6f5
report="reproduction/reports/$id/verify_publication.py"
test -d "$repo/.git"
test "$(git -C "$repo" symbolic-ref --short HEAD)" = "$branch"

if [[ "$mode" == seal ]]; then
  test "$(cat "$run/jobs/assemble.exit")" = 0
  python3 -B "$repo/$report" "$repo" "$id" >"$archive/server_verification.json"
  head=$(git -C "$repo" rev-parse HEAD)
  if [[ "$head" == "$parent" ]]; then
    git -C "$repo" add -- research reproduction
    git -C "$repo" diff --cached --check -- '*.py' '*.sh'
    python3 - "$repo" <<'PY'
import pathlib,re,subprocess,sys
p=pathlib.Path(sys.argv[1])
z=subprocess.check_output(['git','-C',str(p),'diff','--cached','--name-only','-z']).decode().split('\0')
paths=[pathlib.PurePosixPath(s) for s in z if s]
assert paths and all(f.parts[0] in ('research','reproduction') for f in paths)
reject={'.pth','.pt','.safetensors','.hdf5','.ckpt','.pem','.key','.bin','.whl','.deb'}
for f in paths:
 q=p/f
 assert q.is_file() and not q.is_symlink() and f.suffix.lower() not in reject and q.stat().st_size<10*2**20, f
 if f.suffix.lower() not in {'.png','.jpg','.jpeg'}:
  data=q.read_bytes()
  assert not re.search(br'-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|(?:ghp_|github_pat_)[A-Za-z0-9_]{25,}|x-access-token:[A-Za-z0-9_]{20,}@',data), f
PY
    git -C "$repo" commit -qm "Reproduce native LIBERO task 0 and audit fixed-budget spatial readouts"
  fi
  commit=$(git -C "$repo" rev-parse HEAD)
  test "$(git -C "$repo" rev-parse HEAD^)" = "$parent"
  test -z "$(git -C "$repo" status --porcelain)"
  if [[ ! -d "$snapshots/$commit" ]]; then
    tmp=$(mktemp -d "$snapshots/.libero-50e-XXXXXX")
    git -C "$repo" archive "$commit" research reproduction | tar -xf - -C "$tmp"
    python3 -B "$tmp/$report" "$tmp" "$id" >"$archive/snapshot_verification.json"
    mv -T "$tmp" "$snapshots/$commit"
  fi
  bundle="$archive/$id.bundle"
  if [[ ! -e "$bundle" ]]; then git -C "$repo" bundle create "$bundle" "$branch"; fi
  git -C "$repo" bundle verify "$bundle" >/dev/null
  sha256sum "$bundle" | awk '{print $1}' >"$archive/bundle.sha256"
  printf '%s\n' "$commit" >"$archive/server_commit.txt"
  cat "$archive/server_verification.json"
  printf 'server commit %s\n' "$commit"
elif [[ "$mode" == push ]]; then
  : "${REPOSITORY_PUSH_URL:?supply the authorized target repository URL}"
  case "$REPOSITORY_PUSH_URL" in
    https://github.com/youngtree2005-lab/ICML.git|ssh://git@ssh.github.com:443/youngtree2005-lab/ICML.git) ;;
    *) echo "unexpected repository";exit 2 ;;
  esac
  commit=$(cat "$archive/server_commit.txt")
  test "$(git -C "$repo" rev-parse HEAD)" = "$commit"
  existing=$(git ls-remote "$REPOSITORY_PUSH_URL" "refs/heads/$branch" | awk '{print $1}')
  [[ -z "$existing" || "$existing" == "$commit" ]]
  git -C "$repo" push "$REPOSITORY_PUSH_URL" "refs/heads/$branch:refs/heads/$branch"
  test "$(git ls-remote "$REPOSITORY_PUSH_URL" "refs/heads/$branch" | awk '{print $1}')" = "$commit"
  check="$run/github-readback"
  mkdir -p "$XDG_CONFIG_HOME/git"
  if ! git config --file "$XDG_CONFIG_HOME/git/config" --get-all safe.directory | grep -Fxq "$check"; then
    git config --file "$XDG_CONFIG_HOME/git/config" --add safe.directory "$check"
  fi
  if [[ ! -d "$check/.git" ]]; then git init -q "$check"; fi
  git -C "$check" fetch -q --depth=1 "$REPOSITORY_PUSH_URL" "refs/heads/$branch"
  test "$(git -C "$check" rev-parse FETCH_HEAD)" = "$commit"
  git -C "$check" checkout -q --detach FETCH_HEAD
  python3 -B "$check/$report" "$check" "$id" >"$archive/github_readback_verification.json"
  cmp "$archive/server_verification.json" "$archive/github_readback_verification.json"
  cat "$archive/github_readback_verification.json"
  echo "GitHub readback $commit"
else
  exit 2
fi

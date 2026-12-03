#!/usr/bin/env bash
set -euo pipefail
R="$1"
export CUDA_VISIBLE_DEVICES="" GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1
kind="$2"
case "$kind" in
 original_3dgs) url=https://github.com/graphdeco-inria/gaussian-splatting.git; sha=54c035f7834b564019656c3e3fcc3646292f727d;;
 libero_bc) url=https://github.com/Lifelong-Robot-Learning/LIBERO.git; sha=8f1084e3132a39270c3a13ebe37270a43ece2a01;;
 *) exit 2;;
esac
repo="$R/repos/$kind"
if ! test -d "$repo/.git"; then git init -q "$repo"; git -C "$repo" remote add origin "$url"; fi
test "$(git -C "$repo" remote get-url origin)" = "$url"
if ! git -C "$repo" cat-file -e "$sha^{commit}" 2>/dev/null; then
  git -C "$repo" fetch --depth=1 --no-tags origin "$sha"
fi
git -C "$repo" checkout -q --detach "$sha"
if test "$kind" = original_3dgs; then
  git -C "$repo" submodule update --init --recursive --depth 1 -- submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim
  git -C "$repo" submodule status --recursive
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
du -sb "$repo"
echo "$kind $sha ready"

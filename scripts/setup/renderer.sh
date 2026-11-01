#!/usr/bin/env bash
# Unpack the NuRec renderer image into third_party/nre-rootfs without a container daemon or root. NGC does not allow
# redistribution, so every user pulls it: anonymous, by digest, every layer sha256-checked. 14.3 GB to fetch, 38 GB unpacked.
#   renderer.sh           all layers; a rerun resumes
#   renderer.sh --probe   the manifest and one small layer into a scratch directory; the rootfs is not touched
source "$(dirname "$0")/common.sh"
REGISTRY=https://nvcr.io
STATE=$NRE_ROOT.pull; M=$STATE/manifest.json
mkdir -p "$STATE/layers"
die() { echo "renderer: $*" >&2; exit 1; }

# The registry's 401 names its token service; the anonymous scope needs no account. A token lives minutes, so each request takes one.
token() {
  local auth realm service
  auth=$(curl -sSI -m 30 "$REGISTRY/v2/" | tr -d '\r' | grep -i '^www-authenticate:')
  realm=$(sed -E 's/.*realm="([^"]+)".*/\1/' <<<"$auth"); service=$(sed -E 's/.*service="([^"]+)".*/\1/' <<<"$auth")
  curl -fsS -m 30 -G "$realm" --data-urlencode "service=$service" --data-urlencode "scope=repository:$NRE_IMAGE:pull" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])'
}

fetch_layer() {  # digest size file: resumes through cut connections, then checks the hash
  local tries=0
  until [[ $(stat -c%s "$3" 2>/dev/null || echo 0) == "$2" ]]; do
    (( ++tries <= 200 )) || die "layer $1: too many tries"
    curl -fsSL -C - -H "Authorization: Bearer $(token)" --speed-limit 10000 --speed-time 60 --max-time 540 \
      -o "$3" "$REGISTRY/v2/$NRE_IMAGE/blobs/$1" || sleep 5
  done
  [[ sha256:$(sha256sum "$3" | cut -d' ' -f1) == "$1" ]] || { rm -f "$3"; die "layer $1: sha256 mismatch"; }
}

unpack_layer() {  # file root: .wh.<name> removes <name> from the layers below, .wh..wh..opq empties its directory
  local w dir b
  while read -r w; do
    dir=$(dirname "$w"); b=$(basename "$w")
    if [[ $b == .wh..wh..opq ]]; then find "$2/$dir" -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
    else rm -rf "${2:?}/$dir/${b#.wh.}"; fi
  done < <(tar -tzf "$1" | grep -E '(^|/)\.wh\.' || true)
  tar -xzf "$1" -C "$2" --no-same-owner --exclude='.wh.*' --delay-directory-restore
  chmod -R u+rwX "$2" 2>/dev/null || true
}

curl -fsSL -m 60 -H "Authorization: Bearer $(token)" -H "Accept: application/vnd.docker.distribution.manifest.v2+json" \
  -o "$M" "$REGISTRY/v2/$NRE_IMAGE/manifests/$NRE_DIGEST"
[[ sha256:$(sha256sum "$M" | cut -d' ' -f1) == "$NRE_DIGEST" ]] || die "manifest does not match $NRE_DIGEST"
mapfile -t layers < <(python3 -c 'import json, sys; [print(l["digest"], l["size"]) for l in json.load(open(sys.argv[1]))["layers"]]' "$M")
total=$(awk '{s += $2} END {printf "%.1f", s / 1e9}' <<<"$(printf '%s\n' "${layers[@]}")")
echo "$NRE_IMAGE@$NRE_DIGEST: ${#layers[@]} layers, $total GB"

if [[ ${1:-} == --probe ]]; then
  read -r d sz < <(printf '%s\n' "${layers[@]}" | awk '$2 < 5e7' | sort -k2 -n | tail -1)
  f=$STATE/probe.tgz; scratch=$STATE/probe; mkdir -p "$scratch"
  s0=$(date +%s.%N); fetch_layer "$d" "$sz" "$f"; s1=$(date +%s.%N)
  unpack_layer "$f" "$scratch"
  echo "probe ok: $d $sz bytes in $(awk "BEGIN {printf \"%.1f\", $s1 - $s0}") s, $(find "$scratch" -type f | wc -l) files"
  rm -rf "$f" "$scratch"
  exit 0
fi

(( $(df -BG --output=avail "$STATE" | tail -1 | tr -dc 0-9) >= 60 )) || die "need 60 GB free under $STATE"
mkdir -p "$NRE_ROOT"; i=0
for e in "${layers[@]}"; do
  read -r d sz <<<"$e"; h=${d#sha256:}; i=$((i + 1)); f=$STATE/layers/$h.tgz
  [[ -e $STATE/layers/$h.done ]] && continue
  fetch_layer "$d" "$sz" "$f"
  unpack_layer "$f" "$NRE_ROOT"
  touch "$STATE/layers/$h.done"; rm -f "$f"
  echo "layer $i/${#layers[@]} ok, $sz bytes"
done
echo "$NRE_DIGEST" > "$STATE/DONE"
du -sh "$NRE_ROOT"

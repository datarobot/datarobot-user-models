#!/bin/sh
# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# All rights reserved.
# This is proprietary source code of DataRobot, Inc. and its affiliates.
#
# Released under the terms of DataRobot Tool and Utility Agreement.

# Remove the Chainguard legacy provider from an OpenSSL config and make sure
# OpenSSL's default provider is activated instead. Safe to run on a stock
# Chainguard file, on one where the legacy provider was already removed, or on
# one that sets CHAINGUARD_LEGACY_ALLOWED = 0 and activates the default provider.
# Running it twice gives the same file.
set -eu
cnf="${1:-/etc/ssl/openssl.cnf}"
tmp="$cnf.sub213"
trap 'rm -f "$tmp" "$tmp.2"' EXIT
hdr='^[[:space:]]*\[[[:space:]]*'
end='[[:space:]]*\][[:space:]]*$'

# Drop [legacy_sect], the legacy entry in the provider list and the variable that activates it.
awk -v hdr="$hdr" -v end="$end" '
  /^[[:space:]]*\[/ { in_legacy = ($0 ~ (hdr "legacy_sect" end)) }
  in_legacy { next }
  /^[[:space:]]*CHAINGUARD_LEGACY_ALLOWED[[:space:]]*=/ { next }
  /^[[:space:]]*legacy[[:space:]]*=[[:space:]]*legacy_sect[[:space:]]*$/ { next }
  { print }
' "$cnf" > "$tmp"

# The provider list section, from "providers = <name>".
psect=$(awk -F= '/^[[:space:]]*providers[[:space:]]*=/ { gsub(/[[:space:]]/, "", $2); print $2; exit }' "$tmp")
[ -n "$psect" ] || { echo "fix-openssl-cnf.sh: no providers = line in $cnf" >&2; exit 1; }

# Add "default = default_sect" after "base = base_sect" unless the list already has a default entry.
awk -v hdr="$hdr" -v end="$end" -v ps="$psect" '
  /^[[:space:]]*\[/ { in_ps = ($0 ~ (hdr ps end)) }
  in_ps && /^[[:space:]]*default[[:space:]]*=/ { has = 1 }
  { lines[NR] = $0; if (in_ps && $0 ~ /^[[:space:]]*base[[:space:]]*=/) at = NR }
  END {
    for (i = 1; i <= NR; i++) {
      print lines[i]
      if (!has && i == at) print "default = default_sect"
    }
  }
' "$tmp" > "$tmp.2"
mv "$tmp.2" "$tmp"

# The section the default entry points at, and add it at the end of the file if it doesn't exist.
# A new section at the end can't absorb another section's keys.
dsect=$(awk -F= -v hdr="$hdr" -v end="$end" -v ps="$psect" '
  /^[[:space:]]*\[/ { in_ps = ($0 ~ (hdr ps end)) }
  in_ps && /^[[:space:]]*default[[:space:]]*=/ { gsub(/[[:space:]]/, "", $2); print $2; exit }
' "$tmp")
[ -n "$dsect" ] || { echo "fix-openssl-cnf.sh: could not add a default provider to [$psect] in $cnf" >&2; exit 1; }
if ! grep -q "$hdr$dsect$end" "$tmp"; then
  printf '\n[%s]\nactivate = 1\n' "$dsect" >> "$tmp"
fi

# awk succeeds even when nothing matched, so check the result.
awk -v hdr="$hdr" -v end="$end" -v ds="$dsect" '
  /^[[:space:]]*\[/ { in_ds = ($0 ~ (hdr ds end)) }
  in_ds && /^[[:space:]]*activate[[:space:]]*=[[:space:]]*(1|yes|true|on)[[:space:]]*$/ { ok = 1 }
  END { exit !ok }
' "$tmp" || { echo "fix-openssl-cnf.sh: [$dsect] does not activate the default provider in $cnf" >&2; exit 1; }
# With the default provider active, this line is what keeps plain fetches on the FIPS provider.
grep -q '^[[:space:]]*default_properties[[:space:]]*=[[:space:]]*fips=yes[[:space:]]*$' "$tmp" ||
  { echo "fix-openssl-cnf.sh: $cnf does not set default_properties = fips=yes" >&2; exit 1; }
# set -e ignores a pipeline negated with !, so this check fails explicitly.
if grep -v '^[[:space:]]*#' "$tmp" | grep -q -e legacy -e CHAINGUARD_LEGACY; then
  echo "fix-openssl-cnf.sh: legacy provider still referenced in $tmp" >&2
  exit 1
fi
cat "$tmp" > "$cnf"

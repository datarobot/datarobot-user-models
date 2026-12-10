#!/usr/bin/env bash
# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# All rights reserved.
# This is proprietary source code of DataRobot, Inc. and its affiliates.
#
# Released under the terms of DataRobot Tool and Utility Agreement.

# =============================================================================
# Refresh this environment's dependency lock and version id.
#
# The same refresh as `make update-deps`, without Docker:
#   1. uv.lock starts from the MCP template's lock (template-uv.lock, copied from the
#      template with mcp_core/pyproject.toml, the list of what its server code needs)
#      and is then locked: the image holds the template's versions, so the sync of the
#      bundle's lock that a deployment runs when a container starts installs nothing
#   2. requirements.txt    -- regenerated (the Execution Environment UI package list)
#   3. environmentVersionId bump -- the version id is the image tag; an unbumped
#                                   id is never rebuilt or installed
#
# A new template release: the template's release pipeline copies mcp_core/pyproject.toml
# and template-uv.lock in and runs this, when a third-party version changed. By hand:
# copy dr_mcp/mcp_core/pyproject.toml and dr_mcp/uv.lock from the same template commit.
#
# Requires uv >= 0.10.0 (asserted by required-version in pyproject.toml).
# =============================================================================
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# `uv lock` keeps the versions a lock already holds wherever this environment's own
# requirements (the cve-sync floors in pyproject.toml) allow them, and drops the
# packages only the template's app needs. So starting from the template's lock is all
# it takes to follow it.
cp template-uv.lock uv.lock
uv lock

# Top-level pins only, matching the sibling genai-agents envs; the UI package
# list points readers at uv.lock for the complete picture. The sed strips the
# `; sys_platform == ...` markers uv emits for the [tool.uv] environments list.
# The MCP server code is not in the image, so it is not listed: these are the packages
# a reader looks for first.
uv export --no-hashes --no-annotate --no-header --no-emit-project \
  --no-emit-package datarobot-genai-mcp \
  | grep -E '^(datarobot|fastmcp|mcp)==' | sed 's/ *;.*//' > requirements.txt

# make update-deps passes --no-bump: DRUM's PR job bumps the version id on its own.
if [[ "${1:-}" == "--no-bump" ]]; then
  exit 0
fi

# Bump environmentVersionId (pseudo ObjectId: unix-time + random, the same scheme
# as ../../.harness/scripts/bump_env_info.sh) and keep the tags[] copies in sync.
old_id="$(python3 -c "import json; print(json.load(open('env_info.json'))['environmentVersionId'])")"
new_id="$(python3 -c "import secrets, time; print(format(int(time.time()), '08x') + secrets.token_hex(8))")"
sed -i.bak "s/${old_id}/${new_id}/g" env_info.json && rm -f env_info.json.bak
echo "environmentVersionId: ${old_id} -> ${new_id}"

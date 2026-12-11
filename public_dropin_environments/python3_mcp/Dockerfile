# Copyright 2026 DataRobot, Inc. and its affiliates.
# All rights reserved.
# DataRobot, Inc. Confidential.
# This is unpublished proprietary source code of DataRobot, Inc.
# and its affiliates.
# The copyright notice above does not evidence any actual or intended
# publication of such source code.
#
# Serving-only execution environment for MCP servers. A deliberate narrowing of
# python311_genai_agents: same base image and uv/lock toolchain, only the third-party
# packages the DataRobot MCP template's server needs, and none of the
# Codespaces/Notebooks runtime (no sshd, no Jupyter kernel gateway, no IPython
# extensions, no monitoring agent, no DataRobot CLI). The server code itself is not in
# this image: it travels with each deployment as source.
#
# The environment NAME is deliberately version-less ("[DataRobot] Python 3 MCP",
# precedent: python3_genai_agents): the interpreter inside may move within the
# Python 3 line (3.15 today) without renaming the environment or breaking the
# consumers that reference it by name (af-component-datarobot-mcp defaults).
#
# This image ships NO start script of its own. The model bundle must provide
# /opt/code/start_server.sh (the MCP template ships the reference
# implementation) -- that keeps the runtime `uv sync` of the USER'S lock
# authoritative, so a bundle pinning other third-party versions than the ones
# baked here still runs its own. The bake follows the template's lock
# (make update-deps), so that sync is a no-op for an up-to-date bundle.
#
# Two deployment surfaces, and each constrains this file:
#
#   1. Custom model -- the platform runs the BUNDLE's /opt/code/start_server.sh,
#      which finds the baked venv via ${VENV_DIR}, delta-`uv sync`s the user's
#      project into it, and execs `python -m app.main`.
#   2. Workload API (code-to-workload) -- this image is the BASE for a generated
#      Dockerfile that builds a venv for the bundle with this image's uv (from the
#      bundle's pyproject.toml and uv.lock alone) and sets its own entrypoint and
#      readiness probe. That path is why the uv cache ships WARM (the build then
#      needs no package index and no compiler), why the ENTRYPOINT is explicitly
#      CLEARED and no CMD is set (an inherited
#      entrypoint is prefixed to the generated one and fails immediately -- see
#      the note at the bottom of this file), and why ${VENV_PATH}/bin is
#      on PATH at image level so a bare `python`/`fastmcp` entrypoint resolves
#      without sourcing an activate script.

ARG PYTHON_VERSION=3.15
ARG WORKDIR=/etc/system/mcp
ARG VENV_PATH=${WORKDIR}/.venv
ARG UNAME=mcp
ARG UID=10101
ARG GID=10101
# Writable at build and runtime (custom model / uv); override with --build-arg if needed.
ARG UV_CACHE_DIR=/tmp/uv-cache

# Must stay the `-dev` variant rather than the slim runtime: start_server.sh runs
# `uv sync` at container start, so uv has to be present in the shipped image.
FROM datarobot/mirror_chainguard_datarobot.com_python-fips:${PYTHON_VERSION}-dev AS base

ARG UNAME
ARG UID
ARG GID
ARG WORKDIR
ARG VENV_PATH
ARG UV_CACHE_DIR

USER root

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# uv only: start_server.sh runs `uv sync` at container start. No git and no curl:
# nothing at runtime uses them, and they pull in libcurl, expat and pcre2, which
# regularly need CVE rebuilds. A bundle whose lock pins a git dependency must
# publish that package as a wheel to deploy on this environment.
# hadolint ignore=DL3018,DL3059
RUN apk add --no-cache uv

# Assert the uv version floor. Wolfi carries only the newest uv, so the `apk add` above
# cannot be pinned and the version floats with the apk index. pyproject.toml declares
# exclude-dependencies, which needs uv >= 0.10.0. An older uv rejects that unknown key,
# which fails parsing of the entire [tool.uv] table and takes its own required-version
# guard down with it. uv then only warns, exits 0, and resolves with the exclusions
# silently absent, quietly restoring the packages we dropped for CVE reasons. Fail the
# build here instead. Compared with bash builtins so this needs no awk or sort -V.
# No `${var#pat}` and no `<<<`: Semgrep treats `#` as a comment and stops parsing,
# so it never reaches the non-root USER and reports this image as still root.
RUN set -- $(uv --version) && v="$2" && oifs=$IFS && IFS=. && set -- $v && maj="$1" && min="$2" && IFS=$oifs \
    && if [ "$maj" -eq 0 ] && [ "$min" -lt 10 ]; then \
         echo "ERROR: uv $v is below the 0.10.0 floor required by exclude-dependencies" >&2; \
         exit 1; \
       fi \
    && echo "uv $v satisfies the >=0.10.0 exclude-dependencies floor"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    VENV_PATH=${VENV_PATH} \
    PIP_NO_CACHE_DIR=1

ENV PATH="$VENV_PATH/bin:$PATH"

RUN uv venv ${VENV_PATH}
WORKDIR ${WORKDIR}

# Custom user to run the image from
RUN addgroup -g "$GID" "$UNAME" && \
    adduser -D -u "$UID" -G "$UNAME" -s /bin/bash "$UNAME"

# The uv cache directory is writable by every user: the bundle's `uv sync` at container
# start runs as UID 1000, which is neither the build user nor root.
RUN chown -R "$UNAME:$UNAME" ${WORKDIR} ${VENV_PATH} \
  && mkdir -p "${UV_CACHE_DIR}" \
  && chmod 777 "${UV_CACHE_DIR}"

# Set after root `uv venv` / chown so Kaniko/BuildKit: `uv sync` as $UNAME does not inherit a
# root-owned ${UV_CACHE_DIR} (see sdists-v9/.git permission denied).
ENV UV_CACHE_DIR=${UV_CACHE_DIR}

# Literal rather than `USER $UNAME`: scanners do not expand build args, so an
# ARG-valued USER reads to them as "the stage still ends as root".
USER mcp

FROM base AS builder

ENV UV_COMPILE_BYTECODE=1

ARG WORKDIR
ARG VENV_PATH
ARG UNAME
ARG UID
ARG GID
ARG UV_CACHE_DIR
ARG GIT_COMMIT

LABEL com.datarobot.repo-name="datarobot-user-models"
LABEL com.datarobot.repo-sha=$GIT_COMMIT

COPY --chown=${UID}:${GID} ./pyproject.toml ${WORKDIR}/pyproject.toml
COPY --chown=${UID}:${GID} ./uv.lock ${WORKDIR}/uv.lock
# The list of what the MCP server code needs (no code): the lock names this folder as
# the source of that list (`package = false`: uv installs the list, never the package).
COPY --chown=${UID}:${GID} ./mcp_core/pyproject.toml ${WORKDIR}/mcp_core/pyproject.toml

WORKDIR ${WORKDIR}

# Bakes the dependency set twice over, for the two ways DataRobot uses this image:
# - into ${VENV_PATH}, compiled to bytecode: a custom model's start script syncs its
#   bundle's lock into this venv, and finds nothing to install when the lock matches;
# - into the uv cache: the Workload API's generated Dockerfile builds a fresh venv from
#   the bundle's lock with this image's uv, and with a warm cache that needs no package
#   index and no compiler (the cache holds the cryptography built here).
# UV_LINK_MODE=hardlink for this one sync: the venv's files are links to the cache's, so
# the layer stores each file once. The chown and chmod stay in this RUN for the same
# reason: in a later layer they would copy every file.
# Third-party packages only: the MCP server code is not part of this image (see
# `package = false` in pyproject.toml). Each deployment brings it as source and imports
# it from its own folder, so the image needs a new version only when a third-party
# package changes.
# FIPS 140-3 (INF-1350): cryptography and grpcio build from source against the image's
# OpenSSL (no-binary-package in pyproject.toml). The toolchain (gcc is already in the image)
# and the cargo home are added and removed in this one RUN so they don't ship in a layer;
# it runs as root for apk, so the venv and uv cache are handed back to ${UNAME} at the end.
# GRPC_PYTHON_BUILD_SYSTEM_*: grpcio links the system libssl and zlib instead of its bundled
# BoringSSL and zlib. grpcio 1.85.x compiles against OpenSSL 4 without patches; 1.86.0 does not
# (grpc/grpc#44051). The set this image holds has no grpcio, so pyproject.toml carries no cap;
# one is needed there (<1.86) if the lock ever brings grpcio in before that is fixed.
# -fdelete-null-pointer-checks: the image's gcc wrapper adds -fno-delete-null-pointer-checks
# (openssf.spec), which makes `function_pointer == nullptr` non-constant and breaks
# grpcio 1.85's bundled abseil (hash_policy_traits.h: "is not a constant expression").
USER root
RUN apk add --no-cache rust openssl-dev zlib-dev && \
    . ${VENV_PATH}/bin/activate && \
    CARGO_HOME=/tmp/cargo \
    CFLAGS=-fdelete-null-pointer-checks CXXFLAGS=-fdelete-null-pointer-checks \
    GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1 GRPC_PYTHON_BUILD_SYSTEM_ZLIB=1 \
    UV_LINK_MODE=hardlink uv sync --frozen && \
    apk del --no-cache rust openssl-dev zlib-dev && \
    rm -rf /tmp/cargo && \
    chown -R ${UID}:${GID} ${VENV_PATH} ${UV_CACHE_DIR} && \
    chmod -R 777 ${VENV_PATH} ${UV_CACHE_DIR}

# FIPS 140-3: drop OpenSSL's legacy provider from the image's config (SUB-213). With it
# active, MD5 and MD4 are served for security use. default_properties = fips=yes stays,
# so plain fetches resolve to the FIPS provider. The MCP template's own image uses the same script.
# Every `apk` command goes above this step: apk reads its package index through that
# provider, and fails with "cryptographic library error" once it is gone.
COPY fix-openssl-cnf.sh /tmp/fix-openssl-cnf.sh
RUN sh /tmp/fix-openssl-cnf.sh /etc/ssl/openssl.cnf && rm /tmp/fix-openssl-cnf.sh

# cryptography loads OpenSSL's legacy provider on import unless this is set.
# UV_NO_BINARY_PACKAGE: a later `uv sync` (a deploy syncing its own lock at start) never
# installs the PyPI wheel of these, which carries its own non-FIPS OpenSSL. The template's
# start_server.sh leaves the cryptography built here in place, whatever version the lock
# asks for. A sync that does not, and any bundle that needs grpcio (not held here), fails
# at start.
ENV CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1 \
    UV_NO_BINARY_PACKAGE="cryptography grpcio"

# FIPS validation: the provider's self-test, FIPS mode on with MD5 refused for security use,
# then cryptography (without the legacy provider) and, when the lock has it, grpcio on the
# image's OpenSSL 4 (a wheel with its own OpenSSL or BoringSSL would fail here).
# grpcio is optional: datarobot-genai-mcp exports OpenTelemetry over HTTP only.
RUN /usr/bin/openssl-fips-test && \
    ${VENV_PATH}/bin/python -B -c "import _hashlib, hashlib; assert _hashlib.get_fips_mode(); hashlib.md5(usedforsecurity=False)" && \
    ! ${VENV_PATH}/bin/python -B -c "import hashlib; hashlib.md5()" 2>/dev/null && \
    ${VENV_PATH}/bin/python -B -c "from cryptography.hazmat.bindings._rust import openssl; assert not openssl._legacy_provider_loaded, 'legacy provider loaded'" && \
    ${VENV_PATH}/bin/python -B -c "from cryptography.hazmat.backends.openssl.backend import backend; assert backend._fips_enabled, 'cryptography is not on the FIPS provider'; print('cryptography FIPS: ok')" && \
    ${VENV_PATH}/bin/python -B -c "import glob, importlib.util; spec = importlib.util.find_spec('grpc'); so = glob.glob(spec.submodule_search_locations[0] + '/_cython/cygrpc*.so') if spec else []; assert spec is None or (so and b'libssl.so.4' in open(so[0], 'rb').read()), 'grpcio does not link the system libssl.so.4'; print('grpcio system OpenSSL: ok' if spec else 'grpcio: not installed')"

# FIPS 140-3 (INF-1349): halt any Python process when the crypto module fails, at startup and
# periodically. Same files as python3_genai_agents (ALIFE-334); see fips/sitecustomize.py.
# After the build steps above, so they don't run under the guard.
COPY ./fips /etc/datarobot-fips/
# DATAROBOT_FIPS_ENFORCE=true: the guard also halts when OpenSSL is not in FIPS mode.
ENV PYTHONPATH="/etc/datarobot-fips" \
    DATAROBOT_FIPS_ENFORCE=true

USER root
# Custom model deployments and workloads run as securityContext.runAsUser: 1000, which is
# neither the build user nor root -- grant /opt (where the bundle's start script may fall
# back to a project-local venv) to all users to avoid access errors. /opt/code is where
# the platform unpacks the custom-model bundle. (The uv cache was made readable and
# writable by every user in the RUN that filled it: root's uv leaves folders only root
# can open, and the bundle's `uv sync` at start runs as uid 1000.)
RUN mkdir -p /opt/code && chmod a+rwx /opt /opt/code

# No start script is baked here on purpose: the bundle must ship its own
# /opt/code/start_server.sh (see the header note), which the platform invokes for
# custom models. A bundle without one fails at start with the platform's own error.

# Last USER must be non-root. Platform runtimes still override this with
# securityContext.runAsUser: 1000; this is the default for docker run and scanners.
USER mcp

WORKDIR /
# PATH is deliberately not restated here -- `PATH="$VENV_PATH/bin:$PATH"` is set in the
# base stage and inherited, and re-prepending it would only duplicate the entry.
# VENV_DIR points at the venv BAKED at image build time: the bundle's start_server.sh
# checks ${VENV_DIR}/bin/activate, so its `uv sync --frozen --active` becomes a fast
# delta-sync of the user's lock into the warm venv instead of building a fresh one.
ENV VENV_DIR=${VENV_PATH} \
    UV_CACHE_DIR=${UV_CACHE_DIR} \
    UV_LINK_MODE=copy \
    HOME=/opt \
    CODE_DIR=/opt/code \
    ADDRESS=0.0.0.0:8080 \
    PYTHONUNBUFFERED=1
# grpcio otherwise uses its own bundled roots.pem instead of the system CA bundle.
ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

# MCP server port. The only port this environment exposes.
EXPOSE 8080

# Clear the ENTRYPOINT, don't merely omit one. The chainguard python-fips base sets
# ENTRYPOINT ["/usr/bin/python"], so omitting the instruction INHERITS it -- and an
# inherited entrypoint is prefixed to whatever the Workload API's generated Dockerfile
# supplies, producing `python /usr/bin/python -m app.main` and an immediate failure.
# Both other MCP images in the fleet do the same for the same reason:
# ../dr_mcp_execute_sandbox_minimal/Dockerfile resets it to the venv interpreter, and
# af-component-datarobot-mcp's template Dockerfile carries a bare `ENTRYPOINT []`.
# python311_genai_agents does NOT do this; that path is untested because the MCP
# template defaults to a provided Dockerfile rather than a generated one.
ENTRYPOINT []

# No CMD either -- see the header note.

# Copyright 2025 DataRobot, Inc. and its affiliates.
# All rights reserved.
# DataRobot, Inc. Confidential.
# This is unpublished proprietary source code of DataRobot, Inc.
# and its affiliates.
# The copyright notice above does not evidence any actual or intended
# publication of such source code.

ARG WORKDIR=/etc/system/kernel
ARG AGENTDIR=/etc/system/kernel/agent
ARG VENV_PATH=${WORKDIR}/.venv
ARG UNAME=notebooks
ARG UID=10101
ARG GID=10101
# Python version baked into the image
ARG PYTHON_VERSION=3.13
# Writable at build and runtime (custom model / uv); override with --build-arg if needed.
ARG UV_CACHE_DIR=/tmp/uv-cache

# This is the python 3.13 base image from Chainguard
FROM datarobot/mirror_chainguard_datarobot.com_python-fips:${PYTHON_VERSION}-dev AS base

ARG PYTHON_VERSION
ARG UNAME
ARG UID
ARG GID
ARG WORKDIR
ARG AGENTDIR
ARG VENV_PATH
ARG UV_CACHE_DIR

USER root

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Minimum versions for the CA root store remediation. apk fails the build instead of
# silently keeping an older package from a stale base image or mirror.
# pip and py3-pip-wheel matter because pip vendors its own certifi (py3-pip-wheel seeds
# the user venv that setup-venv.sh creates); uv bundles webpki roots.
# hadolint ignore=DL3018,DL3059
RUN apk add --no-cache 'ca-certificates-bundle>=20260909-r3' 'uv>=0.13.4' \
    "py${PYTHON_VERSION}-pip>=26.2.2" 'py3-pip-wheel>=26.2.2' openssh-server \
    && rm -f /etc/ssh/ssh_host_*

# glibc-2.44 and its ld-linux, libcrypt1, dev, iconv-common and locale-posix subpackages >= 2.44-r34
# (CVE-2026-100290, CVE-2026-115819, CVE-2026-136270, CVE-2026-146838), libexpat1 >= 2.11.0-r0
# (CVE-2026-124317, CVE-2026-128241), openssl-4.0 >= 4.0.4-r0 (CVE-2026-121481,
# CVE-2026-107494, CVE-2026-107493, CVE-2026-95691 and 9 more) and git >= 2.56.1
# (CVE-2026-105437, CVE-2026-111760, CVE-2026-113408, CVE-2026-114466, CVE-2026-114467,
# CVE-2026-114469) come from the base image. A floor on an installed package makes apk upgrade it, and fails the build if the
# mirror has no such build yet.
# hadolint ignore=DL3018,DL3059
RUN apk add --no-cache rust 'glibc-2.44>=2.44-r34' 'ld-linux-2.44>=2.44-r34' \
    'libcrypt1-2.44>=2.44-r34' 'glibc-2.44-dev>=2.44-r34' 'glibc-2.44-iconv-common>=2.44-r34' \
    'glibc-2.44-locale-posix>=2.44-r34' \
    'libexpat1>=2.11.0-r0' 'git>=2.56.1' \
    'openssl-4.0-libcrypto>=4.0.4-r0' 'openssl-4.0-libssl>=4.0.4-r0'

# linux-pam (an openssh-server dependency) installs unix_chkpwd setgid-shadow so PAM
# can read /etc/shadow. Nothing here reaches pam_unix auth: sshd is pubkey-only and runs
# unprivileged, and accounts are created passwordless. Drop the setgid bit but keep the
# binary, so a future PAM stack referencing it fails closed rather than with ENOENT.
RUN if [ -e /usr/bin/unix_chkpwd ]; then chmod g-s /usr/bin/unix_chkpwd; fi

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPYCACHEPREFIX=/tmp/.python_cache \
    UV_COMPILE_BYTECODE=1 \
    VENV_PATH=${VENV_PATH} \
    PIP_NO_CACHE_DIR=1 \
    NOTEBOOKS_KERNEL="python" \
    DEEPEVAL_HOME=/tmp/.deepeval \
    DEEPEVAL_TELEMETRY_OPT_OUT="YES"

# grpcio ships its own roots.pem; point it at the system bundle instead. Agents can pull
# grpcio in at runtime (e.g. OTLP gRPC exporters), so this is set for every stage.
ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

ENV PATH="$VENV_PATH/bin:$PATH" \
    PYTHONPATH="/etc/datarobot-fips:/home/notebooks/.ipython/extensions:/home/notebooks/storage"

RUN uv venv ${VENV_PATH}
WORKDIR ${WORKDIR}

COPY ./agent/agent.py ./agent/cgroup_watchers.py ${AGENTDIR}/
COPY ./jupyter_kernel_gateway_config.py ${WORKDIR}/jupyter_kernel_gateway_config.py
COPY ./start_server_codespaces.sh ${WORKDIR}/start_server.sh
COPY ./ipython_config.py /etc/ipython/
COPY ./fips /etc/datarobot-fips/
COPY ./extensions /etc/ipython/extensions

# Adding SSHD requirements
COPY ./sshd_config /etc/ssh/
RUN cp -a /etc/ssh /etc/ssh.cache && rm -rf /var/lib/apt/lists/*
RUN mkdir /etc/authorized_keys

# Custom user to run the image from
RUN addgroup -g "$GID" "$UNAME" && \
    adduser -D -u "$UID" -G "$UNAME" -s /bin/bash "$UNAME"

# Prompt customizations
COPY ./setup-prompt.sh /etc/profile.d/setup-prompt.sh

# additional setup scripts
COPY ./setup-ssh.sh ./common-user-limits.sh ./setup-venv.sh ${WORKDIR}/

# Adding SSHD requirements
RUN chown -R $UNAME:$UNAME ${WORKDIR} ${VENV_PATH} /home/notebooks /etc/ssh /etc/authorized_keys \
  # sshd prep
  && touch /etc/profile.d/notebooks-load-env.sh \
  && chown -R $UNAME:$UNAME /etc/profile.d/notebooks-load-env.sh \
  # Limit max processes
  && touch /etc/profile.d/bash-profile-load.sh \
  && chown -R $UNAME:$UNAME /etc/profile.d/bash-profile-load.sh \
  && mkdir -p "${UV_CACHE_DIR}" \
  && chown -R "$UNAME:$UNAME" "${UV_CACHE_DIR}"

# Set after root `uv venv` / chown so Kaniko/BuildKit: `uv sync` as notebooks does not inherit a
# root-owned ${UV_CACHE_DIR} (see sdists-v9/.git permission denied).
ENV UV_CACHE_DIR=${UV_CACHE_DIR}

USER $UNAME

# Jupyter Gateway port
EXPOSE 8888
# sshd port
EXPOSE 22

FROM base AS builder
# this stage has only bare minimal of dependencies installed to optimize build time for the local development

ENV UV_COMPILE_BYTECODE=1

ARG WORKDIR
ARG VENV_PATH
ARG UNAME

COPY ./pyproject.toml ${WORKDIR}/pyproject.toml
COPY ./uv.lock ${WORKDIR}/uv.lock

WORKDIR ${WORKDIR}
USER $UNAME

RUN . ${VENV_PATH}/bin/activate && \
    uv sync --frozen --extra agentic_playground && \
    uv cache clean && mkdir -p "${UV_CACHE_DIR}" && \
    chmod -R 777 ${VENV_PATH}
WORKDIR /

RUN rm ${VENV_PATH}/share/jupyter/kernels/python3/kernel.json && chmod a+x ${WORKDIR}/start_server.sh
COPY ./kernel.json ${VENV_PATH}/share/jupyter/kernels/python3/

# Monitoring agent port
EXPOSE 8889

# CMPT-5321 / Kaniko: continue from builder so the kernel .venv is not re-tarred across
# COPY --from=builder (snapshot symlink / ownership issues).
FROM builder AS kernel
# this stage is what actually going to be run as kernel image and it's clean from all build junks

ARG UNAME=notebooks
ARG GIT_COMMIT
ARG VENV_PATH
ARG UV_CACHE_DIR=/tmp/uv-cache

LABEL com.datarobot.repo-name="notebooks"
LABEL com.datarobot.repo-sha=$GIT_COMMIT

USER root
# Custom model deployments run as uid 1000 and bootstrap the agent venv at runtime,
# so the code dir, the venv dir and the uv cache must be writable by everyone.
RUN mkdir -p /opt/venv /opt/code && chmod a+rwx /opt/venv /opt/code "${UV_CACHE_DIR}"
USER $UNAME

# start_server.sh is not baked in: the agent ships its own into /opt/code.
# UV_PYTHON_DOWNLOADS=never: a downloaded CPython links its own non-FIPS OpenSSL, so an agent whose
# requires-python does not match the image fails at uv venv instead of at the first python start.
ENV VENV_DIR=/opt/venv \
    UV_CACHE_DIR=${UV_CACHE_DIR} \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HOME=/opt \
    CODE_DIR=/opt/code \
    ADDRESS=0.0.0.0:8080

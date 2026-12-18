# Copyright 2026 DataRobot, Inc. and its affiliates.
# All rights reserved.
# DataRobot, Inc. Confidential.
# This is unpublished proprietary source code of DataRobot, Inc.
# and its affiliates.
# The copyright notice above does not evidence any actual or intended
# publication of such source code.

ARG WORKDIR=/etc/system/kernel
ARG AGENTDIR=/etc/system/kernel/agent
ARG VENV_PATH=${WORKDIR}/.venv
ARG PYTHON_VERSION=3.13

ARG UNAME=notebooks
ARG UID=10101
ARG GID=10101

ARG CLI_VERSION=v0.27.2
ARG GITHELPER_VERSION=v0.0.41
ARG OPENCODE_VERSION=1.19.4
# sha256 of opencode-linux-x64.tar.gz for OPENCODE_VERSION; update both together
ARG OPENCODE_SHA256=849bd6b3d959a1d2ef200ed1634a51c79a45ca236aa26665d75debd694805cce
ARG OPENCODE_DATAROBOT_SKILLS_VERSION=1.34.0

ARG ENVIRONMENT_VERSION_ID
ARG GIT_COMMIT
# Cache-busting value: 'ENVIRONMENT_VERSION_ID:<id>' if set, else GIT_COMMIT, else 'no-cache-buster'.
# Computed globally so every stage can inherit it via a bare `ARG CACHE_BUSTER`.
ARG CACHE_BUSTER="${ENVIRONMENT_VERSION_ID:+ENVIRONMENT_VERSION_ID:$ENVIRONMENT_VERSION_ID}"
ARG CACHE_BUSTER="${CACHE_BUSTER:-$GIT_COMMIT}"
ARG CACHE_BUSTER="${CACHE_BUSTER:-no-cache-buster}"

# This is a private production chain-guard image that is stored in DataRobot's private registry.
# Replace it with your own production chain-guard image if you build your own.
FROM datarobot/mirror_chainguard_datarobot.com_python-fips:${PYTHON_VERSION}-dev AS base

ARG UNAME
ARG UID
ARG GID
ARG WORKDIR
ARG AGENTDIR
ARG VENV_PATH

ARG CACHE_BUSTER

ARG GITHELPER_VERSION
ARG PYTHON_VERSION

# Set the SHELL option -o pipefail before RUN with a pipe in it.
# Rationale: https://github.com/hadolint/hadolint/wiki/DL4006
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

USER root
# libcrypto3: Go FIPS binaries (e.g. drgithelper) dlopen OpenSSL 3, while the base image now ships only OpenSSL 4
# jq: JSON handling in deploy scripts; tmux: terminal sessions that survive a dropped connection, not a pod restart
# libexpat1: comes from the base image; the floor (CVE-2026-124317, CVE-2026-128241) makes apk upgrade it
RUN echo "[Python${PYTHON_VERSION}] ${CACHE_BUSTER}" && \
  apk update && apk add --no-cache gcc libgc++ libstdc++ glibc-dev libffi-dev graphviz \
  openblas git openssh-server busybox coreutils gzip zip unzip wget curl jq tmux \
  openjdk-11 vim nano procps tzdata poppler-utils nodejs npm \
  "pulumi>=3.256.0-r3" pulumi-language-python pulumi-language-yaml pulumi-language-go pulumi-language-nodejs \
  gh uv "task>=3.53.1-r4" bash-completion xdg-utils \
  libcrypto3 "libexpat1>=2.11.0-r0" \
  && rm -f /etc/ssh/ssh_host_* \
  && rm -rf /var/cache/apk/ \
  && ln -sfn /usr/lib/jvm/java-11-openjdk /usr/lib/jvm/default-jvm # Exposing the JDK via the conventional default-jvm symlink

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VENV_PATH=${VENV_PATH} \
    PIP_NO_CACHE_DIR=1 \
    NOTEBOOKS_KERNEL="python" \
    JAVA_HOME=/usr/lib/jvm/default-jvm

ENV PATH="$VENV_PATH/bin:$JAVA_HOME/bin:$PATH" \
  PYTHONPATH="/etc/datarobot-fips:/home/notebooks/.ipython/extensions:/home/notebooks/storage"

RUN python3 -m venv ${VENV_PATH} && pip3 install -U pip setuptools
WORKDIR ${WORKDIR}

# Install git helper binary used for private git authentication in Notebooks/Codepaces
RUN curl -fsSL -o drgithelper https://github.com/datarobot-oss/drgithelper/releases/download/${GITHELPER_VERSION}/drgithelper && chmod +x drgithelper

COPY ./agent/agent.py ./agent/cgroup_watchers.py ${AGENTDIR}/
COPY ./jupyter_kernel_gateway_config.py ./start_server.sh ${WORKDIR}/
COPY ./ipython_config.py /etc/ipython/
COPY ./fips /etc/datarobot-fips/
COPY ./extensions /etc/ipython/extensions

# Adding SSHD requirements
COPY ./sshd_config /etc/ssh/
RUN cp -a /etc/ssh /etc/ssh.cache && rm -rf /var/cache/apk/*
RUN mkdir /etc/authorized_keys

# Custom user to run the image from
RUN addgroup -g "$GID" "$UNAME" && \
    adduser -D -u "$UID" -G "$UNAME" -s /bin/bash "$UNAME"

# Prompt customizations
COPY ./setup-prompt.sh /etc/profile.d/setup-prompt.sh
# FLEET-8918: sorts into the position the generated env file used to occupy, so it still
# runs before setup-prompt.sh sets PS1.
COPY ./notebooks-rw-load.sh /etc/profile.d/notebooks-rw-load.sh

# additional setup scripts
COPY ./setup-ssh.sh ./common-user-limits.sh ./setup-venv.sh ${WORKDIR}/

# Adding SSHD requirements: sshd prep + limit max processes
RUN chown -R $UNAME:$UNAME ${WORKDIR} ${VENV_PATH} /home/notebooks /etc/ssh /etc/authorized_keys \
  # Kept although setup-ssh.sh can now write the generated env file to a volume instead: an
  # empty file here sources as a no-op and means an image a customer already extended cannot
  # miss a path it used to find (FLEET-8918).
  && touch /etc/profile.d/notebooks-load-env.sh \
  && chown -R $UNAME:$UNAME /etc/profile.d/notebooks-load-env.sh \
  && touch /etc/profile.d/bash-profile-load.sh \
  && chown -R $UNAME:$UNAME /etc/profile.d/bash-profile-load.sh \
  # Writable by group 0 only, which the image's own user is not in, so a default install cannot
  # touch it and a session at an assigned uid can give that uid a name sshd will log in (FLEET-8918).
  && chgrp 0 /etc/passwd \
  && chmod g+w /etc/passwd

USER $UNAME

# Jupyter Gateway port
EXPOSE 8888
# sshd port
EXPOSE 22

FROM base AS minimal
# this stage has only bare minimum of dependencies installed to optimize build time for local development

ARG WORKDIR
ARG VENV_PATH

COPY ./dr_requirements.txt ./agent/requirements-agent.txt ${WORKDIR}/
RUN python3 -m pip install --no-cache-dir -r ${WORKDIR}/dr_requirements.txt \
    && python3 -m pip install --no-cache-dir -r ${WORKDIR}/requirements-agent.txt \
    && rm ${WORKDIR}/dr_requirements.txt \
    && rm ${WORKDIR}/requirements-agent.txt \
    && rm ${VENV_PATH}/share/jupyter/kernels/python3/kernel.json \
    && chmod a+x ${WORKDIR}/start_server.sh

# The base image's Python is built against OpenSSL 4, which removed the
# version-specific TLS methods, so the `ssl` module no longer has
# PROTOCOL_TLSv1_2 (only PROTOCOL_TLS, PROTOCOL_TLS_CLIENT, PROTOCOL_TLS_SERVER).
# jupyter_kernel_gateway 3.0.1 (latest release) reads ssl.PROTOCOL_TLSv1_2 in
# a class body, so the gateway crashes on import with AttributeError.
# Swap it for PROTOCOL_TLS_SERVER, which negotiates the highest version both
# sides support (the FIPS config still enforces TLS 1.2 as the minimum). The
# value is only used when the gateway itself serves TLS, which we don't.
# If upstream fixes this, sed becomes a no-op and this step can be removed;
# the import check fails the build if the gateway still can't be imported.
RUN sed -i 's/ssl\.PROTOCOL_TLSv1_2\b/ssl.PROTOCOL_TLS_SERVER/' \
      ${VENV_PATH}/lib/python3.*/site-packages/kernel_gateway/gatewayapp.py \
    && python3 -c "import kernel_gateway"

# Monitoring agent port
EXPOSE 8889

FROM minimal AS builder
# this stage includes all data science dependencies we want to have in the kernel runtime out of the box

ARG UNAME
ARG WORKDIR
ARG VENV_PATH

# Toolchain to build cryptography, grpcio and opencv from source (see the --no-binary lines in
# requirements.txt). This stage is discarded, so the toolchain and headers never reach the kernel image.
USER root
RUN apk update && apk add --no-cache rust openssl-dev cmake make && rm -rf /var/cache/apk/
USER $UNAME

COPY ./kernel.json ${VENV_PATH}/share/jupyter/kernels/python3/
COPY ./requirements.txt ${WORKDIR}/
# Links grpcio to the system libssl instead of its bundled BoringSSL.
ENV GRPC_PYTHON_BUILD_SYSTEM_OPENSSL=1
# Chainguard sets -fno-delete-null-pointer-checks, which breaks the abseil compile inside grpcio.
# WITH_FFMPEG=OFF keeps opencv FFmpeg-free even if a later base image ships FFmpeg headers.
RUN CXXFLAGS=-fdelete-null-pointer-checks CMAKE_ARGS="-DWITH_FFMPEG=OFF" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
  pip3 install --no-cache-dir -r ${WORKDIR}/requirements.txt \
  && rm ${WORKDIR}/requirements.txt

FROM base AS kernel
# this stage is what is actually going to be run as kernel image and it's clean from all build junk

ARG UNAME

ARG WORKDIR
ARG VENV_PATH
ARG GIT_COMMIT
ARG CACHE_BUSTER

ARG CLI_VERSION

ARG OPENCODE_VERSION
ARG OPENCODE_SHA256
ARG OPENCODE_DATAROBOT_SKILLS_VERSION

LABEL com.datarobot.repo-name="notebooks"
LABEL com.datarobot.repo-sha=$GIT_COMMIT

RUN chown -R $UNAME:$UNAME ${WORKDIR} /home/notebooks

COPY --from=builder --chown=$UNAME $WORKDIR $WORKDIR

# FIPS validation of the shipped venv: cryptography must use the FIPS provider, and grpcio must link the
# system libssl (grpcio has no FIPS flag to check).
RUN /usr/bin/openssl-fips-test \
  && python3 -Bc "from cryptography.hazmat.backends.openssl.backend import backend; assert backend._fips_enabled, 'cryptography is not on the FIPS provider'" \
  && python3 -Bc "import sys; sys.path.insert(0, '/etc/datarobot-fips'); import fips_guard; lib = fips_guard.grpc_tls_library(); assert lib == 'openssl', f'grpcio TLS library is {lib}'"

# opencv must import and carry no FFmpeg, or the scanners flag it again. Match FFmpeg's own library names:
# a bare libav* also matches libavif, the AVIF codec that Pillow bundles.
RUN python3 -Bc "import cv2, re; info = cv2.getBuildInformation(); assert not re.search(r'FFMPEG:\s+YES', info), 'opencv was built with FFmpeg'" \
  && test -z "$(find "${VENV_PATH}/lib" \( -name 'libavcodec*' -o -name 'libavformat*' -o -name 'libavutil*' -o -name 'libswscale*' -o -name 'libswresample*' \))"

# Install DR CLI; the version check fails the build if the binary does not match CLI_VERSION
RUN wget -q https://github.com/datarobot-oss/cli/releases/download/"$CLI_VERSION"/dr_"$CLI_VERSION"_Linux_x86_64.tar.gz \
    && mkdir -p /home/notebooks/.local/bin/dr \
    && tar -xvzf dr_"$CLI_VERSION"_Linux_x86_64.tar.gz -C /home/notebooks/.local/bin/dr \
    && rm dr_"$CLI_VERSION"_Linux_x86_64.tar.gz \
    && chmod +x /home/notebooks/.local/bin/dr/dr \
    && /home/notebooks/.local/bin/dr/dr --version | grep -F "DataRobot CLI version: $CLI_VERSION" \
    && mkdir -p /home/notebooks/.local/share/bash-completion/completions \
    && /home/notebooks/.local/bin/dr/dr self completion bash > /home/notebooks/.local/share/bash-completion/completions/dr

RUN echo "[Install DR CLI plugins] ${CACHE_BUSTER}" \
    && /home/notebooks/.local/bin/dr/dr plugin install xp \
    && /home/notebooks/.local/bin/dr/dr plugin install opencode \
    && /home/notebooks/.local/bin/dr/dr plugin install assist

# The pulumi-datarobot resource plugin for the SDK version in requirements.txt, so `pulumi up` in a
# codespace does not download it. The datarobot-agent-application tool check wants it installed too.
# a+rX: pulumi creates PULUMI_HOME owner-only, and a FLEET-8918 session at another uid reads the
# plugin from here (see start_server.sh).
ARG PULUMI_DATAROBOT_VERSION=0.14.5
ARG PULUMI_DATAROBOT_SHA256=3fbbd2552c5a7ae12f149627559aa13d822f3bcf36e9e734b197cf3e356961d1
ENV PULUMI_HOME=/home/notebooks/.pulumi
RUN curl -fsSLo /tmp/pulumi-datarobot.tar.gz "https://github.com/datarobot-community/pulumi-datarobot/releases/download/v${PULUMI_DATAROBOT_VERSION}/pulumi-resource-datarobot-v${PULUMI_DATAROBOT_VERSION}-linux-amd64.tar.gz" \
    && echo "${PULUMI_DATAROBOT_SHA256}  /tmp/pulumi-datarobot.tar.gz" | sha256sum -c - \
    && pulumi plugin install resource datarobot "$PULUMI_DATAROBOT_VERSION" --file /tmp/pulumi-datarobot.tar.gz \
    && rm /tmp/pulumi-datarobot.tar.gz \
    && chmod -R a+rX "$PULUMI_HOME"

# Install opencode CLI from its GitHub release. https://opencode.ai/install now installs
# opencode 2.x only and fails for 1.x versions.
RUN wget -qO /tmp/opencode.tar.gz "https://github.com/anomalyco/opencode/releases/download/v${OPENCODE_VERSION}/opencode-linux-x64.tar.gz" \
    && echo "${OPENCODE_SHA256}  /tmp/opencode.tar.gz" > /tmp/opencode.tar.gz.sha256 \
    && sha256sum -c /tmp/opencode.tar.gz.sha256 \
    && mkdir -p /home/notebooks/.opencode/bin \
    && tar -xzf /tmp/opencode.tar.gz -C /home/notebooks/.opencode/bin \
    && rm /tmp/opencode.tar.gz /tmp/opencode.tar.gz.sha256

# Preinstall opencode plugin dependencies in ~/.opencode, so opencode doesn't install them on every
# start
# Preinstall the opencode-datarobot-skills plugin next to them. dr opencode loads it from
# DR_OPENCODE_BUNDLED_PLUGIN and keeps user upgrades on ~/storage.
RUN { [ -f /home/notebooks/.opencode/package.json ] || echo '{}' > /home/notebooks/.opencode/package.json; } \
    && npm pkg set --prefix /home/notebooks/.opencode --json \
        'overrides={"cross-spawn":"7.1.1","zod":"4.6.6","toml":"5.0.1","@opencode-ai/plugin":{"effect":"4.0.0-beta.103"}}' \
    && npm install --prefix /home/notebooks/.opencode --no-audit --no-fund --ignore-scripts --save-exact \
        --cache /tmp/opencode-npm-cache \
        "@opencode-ai/plugin@${OPENCODE_VERSION}" \
        "opencode-datarobot-skills@${OPENCODE_DATAROBOT_SKILLS_VERSION}" \
    && rm -rf /tmp/opencode-npm-cache

ENV DR_OPENCODE_BUNDLED_PLUGIN=/home/notebooks/.opencode/node_modules/opencode-datarobot-skills

# Preinstall opencode skills from the plugin above, so both share one pinned version.
# dr opencode copies them to ~/storage on first launch; use a real copy, as it doesn't follow symlinks.
RUN mkdir -p /home/notebooks/.config/opencode/skills \
    && cp -r /home/notebooks/.opencode/node_modules/opencode-datarobot-skills/skills/. /home/notebooks/.config/opencode/skills/

# Removing pip, setuptools & other misc. leftovers to avoid security scan reports
RUN find $VENV_PATH/lib/python3.*/site-packages -name "pip-*.dist-info" -type d -exec rm -rf {} + \
  && find $VENV_PATH/lib/python3.*/site-packages -name "setuptools-*.dist-info" -type d -exec rm -rf {} + \
  && find $VENV_PATH/lib/python3.*/site-packages/pip/_vendor -name "bom.cdx.json" -type f -exec rm -f {} +

# This is required for custom models to work with this image
COPY ./start_server_drum.sh /opt/code/start_server.sh
ENV HOME=/opt CODE_DIR=/opt/code ADDRESS=0.0.0.0:8080
# grpcio otherwise uses its own bundled roots.pem instead of the system CA bundle.
ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

PYTHON_VERSION = 3.15
ENV_VERSIONID  = $(shell jq -r .environmentVersionId env_info.json)
ENV_REPONAME   = $(shell jq -r .imageRepository env_info.json)
LABEL_REPONAME = $(notdir $(shell git remote get-url origin || printf 'unknown'))
LABEL_REPOSHA  = $(shell git rev-parse HEAD 2>/dev/null || printf 'unknown')

# Not `uv lock --upgrade`: a deployment syncs the template bundle's own uv.lock into
# this environment's venv every time a container starts. A version that differs from the
# bake is installed again in each new container, and cannot be installed at all on a
# cluster with no package index, or for cryptography (built here from source; the image
# keeps no compiler). update_deps.sh starts uv.lock from the template's lock
# (template-uv.lock) instead, and `uv lock` keeps its versions.
update-deps:
	docker run -v "$(PWD):/work" -w /work --entrypoint /bin/bash "datarobotdev/py-gen-requirements:$(PYTHON_VERSION)" \
	  update_deps.sh --no-bump


image:
	docker build --build-arg PYTHON_VERSION=$(PYTHON_VERSION) . \
	  --label=com.datarobot.repo-sha=$(LABEL_REPOSHA) \
	  --label=com.datarobot.repo-name=$(LABEL_REPONAME) \
	  -t $(ENV_REPONAME):$(ENV_VERSIONID) \
	  -t datarobotdev/$(ENV_REPONAME):$(ENV_VERSIONID)

image-push:
	docker push datarobotdev/$(ENV_REPONAME):$(ENV_VERSIONID)

PYTHON_VERSION = 3.15
ENV_VERSIONID  = $(shell jq -r .environmentVersionId env_info.json)
ENV_REPONAME   = $(shell jq -r .imageRepository env_info.json)
LABEL_REPONAME = $(notdir $(shell git remote get-url origin || printf 'unknown'))
LABEL_REPOSHA  = $(shell git rev-parse HEAD 2>/dev/null || printf 'unknown')

# Not `uv lock --upgrade`: deploys sync the template bundle's own uv.lock into this
# environment's venv at start, so any version that differs from the bake is reinstalled
# on every cold start. align_lock_to_template.py pins every package the two locks share
# to the template's version instead.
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

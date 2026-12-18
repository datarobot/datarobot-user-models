# Agent guide: notebook environments

This directory holds the images behind DataRobot Codespaces and Notebooks.
Read [README.md](README.md) (how images are built and published) and [CONTRIBUTING.md](CONTRIBUTING.md) (review rules) before changing anything here.

## Build and publish rules

* Images are built by CI on pull requests that target `master`. Nothing is built when a pull request merges.
* A build covers only environments whose `env_info.json` changed in the pull request.
* The image is pushed as `datarobotdev/<imageRepository>:<environmentVersionId>`, both read from `env_info.json`.
  Reusing an `environmentVersionId` overwrites the image already published under that tag.
* Pull requests that target a `release/*` branch do not start a build.

## Changing an environment

1. Merge the latest `master` into your branch before you push, so the branch carries the current version-bump pipeline definition.
   Older definitions skip the bump when `master` changed this environment's `env_info.json` after you branched.
2. Edit the `Dockerfile` or `requirements.txt` for the environment.
3. Do not edit `environmentVersionId` or the id-embedded `tags` in `env_info.json`.
   CI pushes an `[auto] Update versions and dependencies` commit to the pull request branch.
4. After pushing, confirm that commit exists and that the `ExecEnv Build` check for your environment passed.
   If the commit is missing, no new image tag will be published. Say so in the pull request instead of merging.
5. If you must bump by hand, use `tools/env_version_update.py --file <env_info.json>`, then replace the old id in `tags`.
   The script does not update `tags`.

## Keep the repository public-safe

This repository is public. Do not put internal URLs, internal pipeline or project names, tickets' contents or customer data in code, commits or pull request descriptions.

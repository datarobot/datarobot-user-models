# Custom Notebook Environment Templates

The [public_dropin_notebook_environments](https://github.com/datarobot/datarobot-user-models/tree/master/public_dropin_notebook_environments)
contains templates for the built-in base notebook environments used in DataRobot.

These environment templates contain the requirements needed in order for the environment to be compatible with 
both DataRobot Notebooks and Custom Models. 
You can extend these templates to include or modify the additional 
dependencies that you want to include for your own custom environments.

In this repository, we currently provide one example environment that you can use and modify:
* [Python 3.11 Base Notebook Environment](python311_notebook_base)

This sample environment defines the libraries available in the environment
and is designed to allow for simple custom notebook environments to be made that
consist solely of your custom packages if necessary.

For detailed information on how to run notebooks that work in these environments, 
reference the link above for the environment.

### Using environments in notebooks

Please see [DataRobot documentation](https://docs.datarobot.com/en/docs/workbench/wb-notebook/wb-code-nb/wb-env-nb.html#custom-environment-images) for more information.

## How the images are built and published

Image builds run in CI on pull requests, not on merge.

* **Trigger.** A pull request that targets `master` and changes files under a `public_dropin_*` directory starts a build.
  Every push to the pull request branch starts it again.
  Pull requests that target any other branch, such as a `release/*` branch, do not start a build.
* **What gets built.** Only environments whose `env_info.json` changed in the pull request are built.
  A change to a `Dockerfile` or `requirements.txt` alone builds nothing new unless `env_info.json` changes as well.
* **What gets pushed.** For each such environment, CI runs `make image && make image-push` from the environment directory.
  The image is pushed as `datarobotdev/<imageRepository>:<environmentVersionId>`, with both values read from `env_info.json`.
  The image is built from the pull request branch, before the merge. Merging does not build anything.
* **Versions.** `environmentVersionId` identifies the image.
  If a build runs with an `environmentVersionId` that was already published, the image under that tag is overwritten.

### Bumping the version

CI normally does this for you: it pushes a commit named `[auto] Update versions and dependencies` to your pull request branch.
That commit sets a new `environmentVersionId` and updates the tags in `env_info.json` that contain it.
Do not edit these values by hand (see [CONTRIBUTING.md](CONTRIBUTING.md)).

The check runs again after each push you make.
An environment you first change in a later push gets its own bump then, and an environment that already has a bump in your branch is not bumped a second time.

Before you push, merge the latest `master` into your branch.
The version-bump pipeline definition runs from your branch, so this also picks up the current one.
Older definitions compared your branch with the tip of `master` instead of its merge base.
With those, if `master` changed this environment's `env_info.json` after you branched (for example, through the weekly version bump), the check mistook that difference for your own bump and skipped it.
The build then re-pushed the old tag with your new sources, which overwrote the image already published under that tag.

Before you merge, check that:

1. the pull request has the `[auto] Update versions and dependencies` commit, and
2. the pull request has a passing `ExecEnv Build` check for your environment.

If the version-bump commit is missing, `env_info.json` still has the old `environmentVersionId`.
The build then re-pushes the existing tag, or does not run at all, and no new image tag is published.
In that case, ask the owning team to bump the version.
As a fallback, run the following from the repository root, then replace the old id inside the `tags` entries.
The script updates only `environmentVersionId`, not `tags`.

```shell
python tools/env_version_update.py --file public_dropin_notebook_environments/<environment>/env_info.json
```

### Release branches

Because builds start only for pull requests to `master`, a backport pull request to a `release/*` branch does not publish an image.
Ask the owning team how to publish the image for a release branch.

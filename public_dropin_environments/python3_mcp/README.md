# Python 3 MCP Drop-In Template Environment

A serving-only execution environment for MCP (Model Context Protocol) servers built
with [FastMCP](https://gofastmcp.com/) and the
[DataRobot MCP template](https://github.com/datarobot-community/datarobot-mcp-template).

It holds the **third-party packages** the template's server needs, at the versions the
template locks, and none of the server's own code: each deployment brings that as source.
That gives the environment two jobs:

- **A fast start.** A deployment whose lock matches finds every package already here,
  compiled, and installs nothing.
- **A start with no package index.** For the same reason, an air-gapped cluster can start
  a server without reaching PyPI or a mirror.

It is a deliberate narrowing of [`python311_genai_agents`](../python311_genai_agents):
same base image, same uv/lock toolchain — but only the MCP dependency line, and none of
the Codespaces/Notebooks runtime. There is no sshd, no Jupyter kernel gateway, no
IPython extensions, no monitoring agent and no DataRobot CLI, and the only port exposed
is 8080.

The environment name is deliberately version-less (precedent:
[`python3_genai_agents`](../python3_genai_agents)): the interpreter inside may move
within the Python 3 line (3.15 today) without renaming the environment or breaking
consumers that reference it by name.

This is not a replacement for
[`dr_mcp_execute_sandbox_minimal`](../dr_mcp_execute_sandbox_minimal), which is a
short-lived sandbox for the `execute_code` MCP *tool*. This environment *hosts* an MCP
server.

## FIPS 140-3

The image enforces FIPS 140-3:

- OpenSSL's legacy provider is removed from the image's config (`fix-openssl-cnf.sh`), and
  `default_properties = fips=yes` stays, so plain fetches resolve to the FIPS provider.
- `cryptography` builds from source against the image's OpenSSL (`no-binary-package` in
  `pyproject.toml`), and `CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1` keeps it from loading the
  legacy provider. `grpcio` is named there too and would build the same way; no lock
  brings it in today.
- The build fails unless the provider's self-test passes, FIPS mode is on, MD5 is refused
  for security use and `cryptography` runs on the FIPS provider.
- `UV_NO_BINARY_PACKAGE` names both packages in the image, so a deploy that syncs its own
  lock at start keeps these source builds when the versions match, and fails at start when
  its lock asks for another version (there is no compiler at runtime), instead of installing
  a PyPI wheel with its own non-FIPS OpenSSL.
- ProdSec's crypto guard (`fips/`) runs at every Python start. With
  `DATAROBOT_FIPS_ENFORCE=true` (set in the image) it halts the process when the crypto
  module fails or OpenSSL is not in FIPS mode.

## Supported libraries

For specific version information and the complete list of included packages, see
[pyproject.toml](pyproject.toml) and [uv.lock](uv.lock). `requirements.txt` is a
generated three-line summary whose only job is to render the package list in the
Execution Environment UI — never edit it by hand (see [update_deps.sh](update_deps.sh)).

## Projects on MCP template 11.14 or older

A project made from MCP template 11.14 or older needs Python below 3.14 and takes the
`datarobot_genai` library from this environment. Versions built since November 2026 run a
newer Python, and from the Python 3.15 version on they hold third-party packages only, so
such a project cannot start on them: its deployment fails at start with
`ModuleNotFoundError` (`No module named 'requests'`, or `No module named 'datarobot_genai'`).

A project gets the latest version when its `.env` names this environment with no version,
or with a version this DataRobot does not have. Either update the project to the current
template, or pin a version it can run on in its `.env`, then deploy again:

```bash
DATAROBOT_DEFAULT_MCP_EXECUTION_ENVIRONMENT_VERSION_ID=6ae27d1900087a4d6a00326a
```

Use the newest of these that this DataRobot has (an 11.14 project was started on both):

| Version ID | Built | Python |
|---|---|---|
| `6ae27d1900087a4d6a00326a` | 29 October 2026 | 3.13 |
| `6abfc7360076b84431000469` | 2 October 2026 | 3.12 |

If it has neither, list its versions and pin the newest one created before 2 November
2026:

```bash
curl -s -H "Authorization: Bearer $DATAROBOT_API_TOKEN" \
  "$DATAROBOT_ENDPOINT/executionEnvironments/6a871a01922a6a76e1a23647/versions/" \
  | python3 -c 'import json, sys; [print(v["id"], v["created"][:10]) for v in json.load(sys.stdin)["data"]]'
```

A pinned project gets no security fixes from newer versions, so plan the update.

## Deployment surfaces

### Custom model

The platform runs `/opt/code/start_server.sh` **from the model bundle** — this image
deliberately ships no start script of its own, so the bundle's script (and therefore the
bundle's own dependency lock) is always authoritative. Package your server with:

```
app/
  main.py          # must be runnable as `python -m app.main`
pyproject.toml
uv.lock
start_server.sh    # the FastMCP template ships the reference script
```

The template's bundle also carries the MCP server code, as `mcp_core.zip` (a custom model
holds at most 100 files, so the template packs the source into one).

The reference `start_server.sh` finds the venv baked into this image via `$VENV_DIR`,
delta-`uv sync --frozen`s the bundle's lock into it (nothing to install, and no network
needed, when the bundle's versions match the baked ones), unpacks the server code, puts it
on the Python path and execs `python -m app.main`. The sync never installs the server code
(the template declares it `package = false`): it is imported from the bundle, so a bundle
always runs its own copy. Because the sync runs against the
*bundle's* lock, a bundle pinning other third-party versions than the baked ones still
runs its own, as long as it can reach a package index. `cryptography` and `grpcio` are the
exceptions: the image takes no ready-made wheel of either (`UV_NO_BINARY_PACKAGE`), to keep
their own non-FIPS OpenSSL out. `cryptography` always stays the image's FIPS build. In a
custom model, the template's `start_server.sh` leaves it in place whatever version the
bundle's lock asks for (a start script that syncs the lock as it is fails at start on
another version). On the Workload API, the platform's build step syncs the lock itself, so
a lock that asks for another version fails at that build: there `cryptography` moves only
together with this image. `grpcio` is not supported: the image holds no build of it, so a
bundle whose tools need it fails, and needs an environment built from the app's
`Dockerfile` instead. Routes
are automatically mounted under the deployment prefix — `drmcp` reads `URL_PREFIX` from
the environment itself (`MCPServerConfig.mount_path`), so nothing needs to be passed to
the server.

### Workload API (code-to-workload)

This image is used as the **base image for a generated Dockerfile**. That Dockerfile
copies the bundle's `pyproject.toml` and `uv.lock` into an empty folder, runs
`uv sync --frozen --no-dev --no-install-project` there with this image's `uv` to build a
venv for the bundle (`/app/.venv`), then copies the rest of the bundle and sets its own
entrypoint and readiness probe. Four properties of the image make that work, and all
four are load-bearing:

1. **The uv cache ships warm**, with every package of the template's lock, including the
   `cryptography` built here against the image's FIPS OpenSSL. With a matching lock the
   generated build installs from the cache: no package index, and no compiler (which the
   image does not have).
2. `$VENV_PATH/bin` is on `PATH` at image level, so an entrypoint like
   `["python", "-m", "app.main"]` resolves without sourcing an activate script.
3. There is **no `ENTRYPOINT`** in this image — an inherited entrypoint would be
   prefixed to the generated one and fail immediately.
4. `HOME`, the uv cache and the venv are writable by UID 1000, and nothing depends on
   `CODE_DIR` being populated.

The install step sees only those two files, so a bundle must not depend on a local folder
as a package. The FastMCP template declares its server code `package = false` for that
reason: uv installs what the code needs and never the code. The template's entrypoint is
`["sh", "start_server.sh"]`, which uses the venv built for the bundle, puts the bundle's
server code on the Python path and starts the server.

## Build locally

1. From the terminal, run
   `tar -czvf py_dropin.tar.gz -C /path/to/public_dropin_environments/python3_mcp/ .`
2. Using either the API or the UI, create a new Custom Environment with the tarball
   created in step 1.

## Keeping dependencies fresh

The bake follows the MCP template. This folder carries two files copied from one template
commit: `mcp_core/pyproject.toml`, the list of what the template's server code needs, and
`template-uv.lock`, the template's `dr_mcp/uv.lock`. Neither holds any code, and

```bash
make update-deps    # or ./update_deps.sh without Docker (also bumps the version id); uv >= 0.10.0
```

starts `uv.lock` from `template-uv.lock`, runs `uv lock` (which keeps the template's
versions wherever this environment's CVE floors allow them) and regenerates
`requirements.txt`; `./update_deps.sh` also bumps `environmentVersionId` (the version id
is the image tag: an unbumped id is never rebuilt or installed). A deployment runs
`uv sync` of its own lock every time a container starts, not on each request. With the
image on the template's versions that sync installs nothing; even when the bake lags, it
keeps a deployed bundle on its own pinned versions.

When a template release changes a third-party version, its release pipeline refreshes
both files, runs `./update_deps.sh` and opens this environment's PR. The release does not
wait for it to merge. A release that changes only the template's own code
needs no new version of this environment. By hand: copy `dr_mcp/mcp_core/pyproject.toml`
and `dr_mcp/uv.lock` from one template commit and run `./update_deps.sh`.

CVE floors live between the `cve-sync:begin` / `cve-sync:end` markers in
`pyproject.toml` and are owned by cve-sync policy, not by this repo.

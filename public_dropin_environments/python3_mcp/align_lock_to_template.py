#!/usr/bin/env python3
# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# All rights reserved.
# This is proprietary source code of DataRobot, Inc. and its affiliates.
#
# Released under the terms of DataRobot Tool and Utility Agreement.
"""Align an EE's uv.lock to a consumer template's lock, so deploys don't reinstall at start.

Use it when a consumer bundle syncs its OWN uv.lock into the EE's baked venv at container
start (the MCP template pattern). Then every package whose version differs from the bake is
downloaded and reinstalled on each cold start. Every package the two locks share is pinned to
the template's version for the image's Python on linux, using `uv lock --upgrade-package`.

- Pins that would break the env's own requirements (cve-sync floors in
  constraint-dependencies) are skipped with a warning: the template is behind and needs a
  refresh first.
- Every package that would move DOWN to follow the template is listed in a warning, so a
  template lock that is behind this environment is seen before it reaches the image.

Run from anywhere; it only touches the env's uv.lock:

    uv run --no-project --with packaging python align_lock_to_template.py \\
        --env-dir <DRUM>/public_dropin_environments/<env> --python 3.13 \\
        --template-lock <path or URL to the template's uv.lock or uv.lock.jinja> \\
        [--dry-run]

`make update-deps` calls it, so every automation that runs update-deps (the PR job, the
scheduled rebuild-all, CVE remediation) keeps this environment aligned to the template.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

# A copier template's lock names its root package with a Jinja expression.
JINJA_EXPRESSION = re.compile(r"\{\{[^}]*\}\}")


def read_lock(source: str) -> dict:
    if source.startswith(("https://", "http://")):
        with urllib.request.urlopen(source, timeout=60) as response:  # noqa: S310
            text = response.read().decode("utf-8")
    else:
        text = Path(source).read_text(encoding="utf-8")
    return tomllib.loads(JINJA_EXPRESSION.sub("template-app", text))


def marker_environment(python: str) -> dict[str, str]:
    return {
        "implementation_name": "cpython",
        "implementation_version": f"{python}.0",
        "os_name": "posix",
        "platform_machine": "x86_64",
        "platform_python_implementation": "CPython",
        "platform_release": "",
        "platform_system": "Linux",
        "platform_version": "",
        "python_full_version": f"{python}.0",
        "python_version": python,
        "sys_platform": "linux",
        "extra": "",
    }


def locked_versions(lock: dict, env: dict[str, str]) -> dict[str, str]:
    """Package name -> the version the lock installs in `env` (project roots skipped)."""
    versions: dict[str, str] = {}
    for package in lock.get("package", []):
        source = package.get("source", {})
        if "version" not in package or "virtual" in source or "editable" in source:
            continue
        markers = package.get("resolution-markers")
        if markers and not any(Marker(m).evaluate(env) for m in markers):
            continue
        name = canonicalize_name(package["name"])
        if versions.setdefault(name, package["version"]) != package["version"]:
            sys.exit(f"error: {name} has two versions for this environment in one lock")
    return versions


def own_requirements(pyproject: dict) -> dict[str, list[Requirement]]:
    uv = pyproject.get("tool", {}).get("uv", {})
    specs = [
        *pyproject.get("project", {}).get("dependencies", []),
        *uv.get("constraint-dependencies", []),
        *uv.get("override-dependencies", []),
    ]
    requirements: dict[str, list[Requirement]] = {}
    for spec in specs:
        requirement = Requirement(spec)
        requirements.setdefault(canonicalize_name(requirement.name), []).append(requirement)
    return requirements


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-dir", default=".", help="the EE folder (pyproject.toml + uv.lock)")
    parser.add_argument("--python", required=True, help="the image's Python, e.g. 3.13")
    parser.add_argument("--template-lock", required=True, help="path or URL of the template lock")
    parser.add_argument("--dry-run", action="store_true", help="print the pins, change nothing")
    args = parser.parse_args()

    env_dir = Path(args.env_dir).resolve()
    env = marker_environment(args.python)
    template = locked_versions(read_lock(args.template_lock), env)
    lock_path = env_dir / "uv.lock"
    current = locked_versions(tomllib.loads(lock_path.read_text("utf-8")), env)
    requirements = own_requirements(tomllib.loads((env_dir / "pyproject.toml").read_text("utf-8")))

    pins: list[str] = []
    skipped: list[str] = []
    for name in sorted(current.keys() & template.keys()):
        wanted = template[name]
        if current[name] == wanted:
            continue
        violated = [
            str(r)
            for r in requirements.get(name, [])
            if not r.specifier.contains(Version(wanted), prereleases=True)
        ]
        if violated:
            skipped.append(
                f"{name}=={wanted} (keeps {current[name]}: violates {', '.join(violated)})"
            )
        else:
            pins.append(f"{name}=={wanted}")

    print(f"{len(pins)} package(s) to pin to the template lock")
    moving_down = [
        f"{pin.split('==')[0]} {current[pin.split('==')[0]]} -> {pin.split('==')[1]}"
        for pin in pins
        if Version(pin.split("==")[1]) < Version(current[pin.split("==")[0]])
    ]
    if moving_down:
        print(
            f"warning: {len(moving_down)} package(s) move DOWN to follow the template lock, which is "
            "behind this environment. Refresh the template's lock first unless that is intended: "
            + ", ".join(moving_down),
            file=sys.stderr,
        )
    for line in skipped:
        print(f"warning: not aligned, the template is behind: {line}", file=sys.stderr)
    if args.dry_run:
        for pin in pins:
            print(f"  {pin}")
        return 0

    command = ["uv", "lock", *(arg for pin in pins for arg in ("--upgrade-package", pin))]
    if subprocess.run(command, cwd=env_dir, check=False).returncode:
        print("error: uv lock failed with the template pins above", file=sys.stderr)
        return 1

    aligned = locked_versions(tomllib.loads(lock_path.read_text("utf-8")), env)
    differing = sorted(n for n in aligned.keys() & template.keys() if aligned[n] != template[n])
    unexpected = [n for n in differing if not any(s.startswith(f"{n}==") for s in skipped)]
    if unexpected:
        print(
            "error: still differs from the template: "
            + ", ".join(f"{n} {aligned[n]} != {template[n]}" for n in unexpected),
            file=sys.stderr,
        )
        return 1
    only_here = sorted(aligned.keys() - template.keys())
    print(
        f"Aligned: {len(aligned) - len(differing) - len(only_here)} shared package(s) match the template"
    )
    if only_here:
        print(f"Not in the template lock: {', '.join(only_here)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

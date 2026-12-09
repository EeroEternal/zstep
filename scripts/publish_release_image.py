#!/usr/bin/env python3
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Fail-closed Docker image build, gate, and public registry publisher for zstep/XEngine.

Designed to run on a trusted Linux orchestrator (e.g., GCP Linux VM or intranet Linux
host) without GitHub Actions. Enforces deterministic pre-publish gates before touching
any public registry:
  1. License redistribution boundary: refuses pushing proprietary vendor SAIL base images
     (`--backend sail`) to public registries; requires `--backend sail-overlay` instead.
  2. Base-image digest pinning: requires `@sha256:` pinned `--base-image` for full runtime
     images (`sm120`, `ascend`) unless `--allow-mutable-base` is passed for local dry-runs.
  3. Release manifest & version parity: validates `zstep.release_manifest.v1` and clean git
     state before publishing.
  4. Privacy / secret leak scan: rejects private RFC1918 IPs, local workstation paths,
     internal registry hostnames, or credential tokens across Dockerfiles and policies.
  5. Explicit authorization gate: `--push` requires `--confirm-publish` (default is dry-run).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from generate_release_manifest import generate_release_manifest

PUBLIC_BACKENDS: dict[str, dict[str, Any]] = {
    "sm120": {
        "dockerfile": "deploy/docker/Dockerfile.sm120",
        "platform": "linux/amd64",
        "requires_base_digest": True,
        "default_tag_suffix": "sm120",
    },
    "ascend": {
        "dockerfile": "deploy/docker/Dockerfile.ascend",
        "platform": "linux/arm64",
        "requires_base_digest": True,
        "default_tag_suffix": "ascend910c",
    },
    "sail-overlay": {
        "dockerfile": "deploy/docker/Dockerfile.sail-overlay",
        "platform": "linux/amd64",
        "requires_base_digest": False,
        "default_tag_suffix": "sail-overlay",
    },
}

_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_ipv4",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("workstation_home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("private_host_storage_path", re.compile(r"/(?:data/models|fast\d+)/")),
    ("internal_registry", re.compile(r"(?:registry\.internal|harbor\.local|cr\.internal)")),
    (
        "credential_assignment",
        re.compile(
            r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
            r"(?:password|passwd|api_key)\s*[:=]\s*[^\s\"']{6,})"
        ),
    ),
)


@dataclass(frozen=True)
class PublishPlan:
    engine: str
    backend: str
    tag: str
    git_sha: str
    dockerfile: str
    platform: str
    base_image: str
    image_ref: str
    mirror_ref: str
    build_cmd: list[str]
    sbom_cmd: list[str]
    sign_cmd: list[str]
    mirror_cmd: list[str]
    manifest_summary: dict[str, Any]
    dry_run: bool


def scan_files_for_privacy_leaks(repo_root: Path, rel_paths: list[str]) -> list[str]:
    """Scan release-bundled files for private IPs, paths, registries, or credentials."""
    violations: list[str] = []
    for rel in rel_paths:
        path = repo_root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in _PRIVACY_PATTERNS:
                if pattern.search(line):
                    violations.append(f"{rel}:{lineno}: matched forbidden privacy pattern `{rule_name}`")
    return violations


def validate_publish_inputs(
    *,
    repo_root: Path,
    engine: str,
    backend: str,
    tag: str,
    registry: str,
    base_image: str,
    mirror_registry: str,
    soc_version: str,
    push: bool,
    confirm_publish: bool,
    allow_dirty: bool,
    allow_mutable_base: bool,
    sign_image: bool,
) -> PublishPlan:
    """Validate all fail-closed release gates and return a deterministic `PublishPlan`."""
    if backend == "sail":
        raise ValueError(
            "[Release-License-01] Refusing to publish full `sail` vendor image to a public registry "
            "| T-Head SAIL SDK / HGGC is proprietary and must not be redistributed publicly "
            "| Fix: pass `--backend sail-overlay` to publish the MIT-only FROM scratch overlay instead."
        )
    if backend not in PUBLIC_BACKENDS:
        raise ValueError(
            f"[Release-Backend-01] Unsupported public backend {backend!r} "
            f"| allowed: {sorted(PUBLIC_BACKENDS)} "
            "| Fix: choose one of `sm120`, `ascend`, or `sail-overlay`."
        )
    if engine not in ("zstep", "xengine"):
        raise ValueError(f"Unsupported engine name {engine!r}; expected `zstep` or `xengine`.")
    if not re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?", tag):
        raise ValueError(
            f"[Release-Tag-01] Invalid release tag {tag!r} "
            "| public tags must be immutable semver tags (e.g. `v1.6.2`) "
            "| Fix: pass `--tag vX.Y.Z`."
        )
    if push and not confirm_publish:
        raise ValueError(
            "[Release-Auth-01] `--push` requires explicit `--confirm-publish` authorization "
            "| public registry publishing is fail-closed by default "
            "| Fix: review `--dry-run` output first, then re-run with `--push --confirm-publish`."
        )

    spec = PUBLIC_BACKENDS[backend]
    dockerfile_rel = str(spec["dockerfile"])
    dockerfile_path = repo_root / dockerfile_rel
    if not dockerfile_path.is_file():
        raise FileNotFoundError(f"Missing Dockerfile: {dockerfile_path}")

    if spec["requires_base_digest"]:
        if not base_image:
            raise ValueError(
                f"[Release-Pin-01] `--base-image` is required for `--backend {backend}` "
                "| public runtime images must pin an immutable `@sha256:` base digest "
                "| Fix: pass `--base-image <repo>@sha256:<64-hex>`."
            )
        if not allow_mutable_base and not re.search(r"@sha256:[0-9a-f]{64}$", base_image):
            raise ValueError(
                f"[Release-Pin-02] Base image {base_image!r} is not pinned by `@sha256:<64-hex>` "
                "| mutable tags break build reproducibility "
                "| Fix: resolve the digest with `docker buildx imagetools inspect` or pass `--allow-mutable-base` for local dry-runs."
            )

    manifest = generate_release_manifest(repo_root)
    if not manifest["python_worker"]["version_matches_rust_workspace"]:
        raise ValueError(
            "[Release-Version-01] Rust workspace version does not match `worker/pyproject.toml` "
            "| version drift breaks release manifest parity "
            "| Fix: align `[workspace.package].version` in `Cargo.toml` and `[project].version` in `worker/pyproject.toml`."
        )
    if manifest["provenance"]["git_dirty"] and not allow_dirty:
        raise ValueError(
            "[Release-Dirty-01] Repository working tree has uncommitted changes "
            "| public releases must come from a clean committed revision "
            "| Fix: commit or use a clean git worktree (or pass `--allow-dirty` for dry-run only)."
        )

    scan_targets = [
        dockerfile_rel,
        "docs/benchmarks/sail_zw810e_dsv41_approved_policy.json",
    ]
    leaks = scan_files_for_privacy_leaks(repo_root, scan_targets)
    if leaks:
        raise ValueError(
            "[Release-Privacy-01] Privacy/secret scan failed:\n" + "\n".join(f"  - {item}" for item in leaks)
        )

    git_sha = str(manifest["provenance"]["git_sha"])
    reg = registry.rstrip("/")
    suffix = str(spec["default_tag_suffix"])
    image_ref = f"{reg}/{engine}:{tag}-{suffix}"
    mirror_ref = f"{mirror_registry.rstrip('/')}/{engine}:{tag}-{suffix}" if mirror_registry else ""

    build_cmd = [
        "docker",
        "buildx",
        "build",
        "--platform",
        str(spec["platform"]),
        "-f",
        dockerfile_rel,
        "--build-arg",
        f"ZSTEP_GIT_REV={git_sha}",
        "-t",
        image_ref,
    ]
    if base_image:
        build_cmd.extend(["--build-arg", f"BASE_IMAGE={base_image}"])
    if backend == "ascend" and soc_version:
        build_cmd.extend(["--build-arg", f"SOC_VERSION={soc_version}"])
    if push:
        build_cmd.append("--push")
    else:
        build_cmd.append("--load")
    build_cmd.append(".")

    sbom_cmd = ["syft", image_ref, "-o", f"spdx-json=dist/{engine}-{tag}-{suffix}.spdx.json"]
    sign_cmd = ["cosign", "sign", "--yes", image_ref] if (push and sign_image) else []
    mirror_cmd = (
        ["skopeo", "copy", "--all", f"docker://{image_ref}", f"docker://{mirror_ref}"]
        if (push and mirror_ref)
        else []
    )

    return PublishPlan(
        engine=engine,
        backend=backend,
        tag=tag,
        git_sha=git_sha,
        dockerfile=dockerfile_rel,
        platform=str(spec["platform"]),
        base_image=base_image,
        image_ref=image_ref,
        mirror_ref=mirror_ref,
        build_cmd=build_cmd,
        sbom_cmd=sbom_cmd,
        sign_cmd=sign_cmd,
        mirror_cmd=mirror_cmd,
        manifest_summary={
            "rust_version": manifest["rust_workspace"]["version"],
            "worker_version": manifest["python_worker"]["version"],
            "git_sha": git_sha,
            "git_dirty": manifest["provenance"]["git_dirty"],
            "dockerfile_sha256": manifest["dockerfiles_sha256"].get(dockerfile_rel, ""),
        },
        dry_run=not push,
    )


def execute_publish_plan(repo_root: Path, plan: PublishPlan, *, run_sbom: bool) -> dict[str, Any]:
    """Execute a validated `PublishPlan` and emit a JSON receipt."""
    dist_dir = repo_root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = dist_dir / f"{plan.engine}-{plan.tag}-{plan.backend}-manifest.json"
    manifest = generate_release_manifest(repo_root)
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    executed: list[list[str]] = []
    if not plan.dry_run:
        subprocess.run(plan.build_cmd, cwd=repo_root, check=True)
        executed.append(plan.build_cmd)
        if run_sbom:
            subprocess.run(plan.sbom_cmd, cwd=repo_root, check=True)
            executed.append(plan.sbom_cmd)
        if plan.sign_cmd:
            subprocess.run(plan.sign_cmd, cwd=repo_root, check=True)
            executed.append(plan.sign_cmd)
        if plan.mirror_cmd:
            subprocess.run(plan.mirror_cmd, cwd=repo_root, check=True)
            executed.append(plan.mirror_cmd)

    return {
        "plan": asdict(plan),
        "manifest_path": str(manifest_out),
        "executed_commands": executed,
        "status": "PUBLISHED" if not plan.dry_run else "DRY_RUN_VALIDATED",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Docker image publisher for zstep/XEngine")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--engine", default="zstep", choices=("zstep", "xengine"))
    parser.add_argument("--backend", required=True, help="Target backend: sm120, ascend, or sail-overlay")
    parser.add_argument("--tag", required=True, help="Immutable semver release tag (e.g. v1.6.2)")
    parser.add_argument("--registry", default="ghcr.io/eeroeternal", help="Primary public OCI registry prefix")
    parser.add_argument("--mirror-registry", default="", help="Optional secondary public mirror (via skopeo)")
    parser.add_argument("--base-image", default="", help="Digest-pinned BASE_IMAGE (@sha256:...) for runtime images")
    parser.add_argument("--soc-version", default="Ascend910_9392", help="Ascend SoC for AOT ops build")
    parser.add_argument("--push", action="store_true", help="Build and push to public registry (requires --confirm-publish)")
    parser.add_argument("--confirm-publish", action="store_true", help="Explicit confirmation required when --push is set")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dirty worktree during local dry-run")
    parser.add_argument("--allow-mutable-base", action="store_true", help="Allow unpinned base tag during local dry-run")
    parser.add_argument("--sign", action="store_true", help="Sign pushed image with cosign")
    parser.add_argument("--sbom", action="store_true", help="Generate SPDX SBOM with syft after push")
    parser.add_argument("--out-json", default="", help="Optional path to write JSON publish receipt")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    try:
        plan = validate_publish_inputs(
            repo_root=repo_root,
            engine=args.engine,
            backend=args.backend,
            tag=args.tag,
            registry=args.registry,
            base_image=args.base_image,
            mirror_registry=args.mirror_registry,
            soc_version=args.soc_version,
            push=args.push,
            confirm_publish=args.confirm_publish,
            allow_dirty=args.allow_dirty,
            allow_mutable_base=args.allow_mutable_base,
            sign_image=args.sign,
        )
        receipt = execute_publish_plan(repo_root, plan, run_sbom=args.sbom)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(receipt, indent=2, ensure_ascii=False)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

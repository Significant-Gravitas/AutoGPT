#!/usr/bin/env python3
"""Vendor skills listed in catalog.yml from their public GitHub repos.

    python tools/vendor.py            # every entry with a GitHub source
    python tools/vendor.py cold-email # one slug

For each entry whose ``source`` is ``owner/repo/path`` the script downloads
the skill folder at the repo's current HEAD, drops the upstream's eval
fixtures and hidden files, copies the repo licence in beside the skill, and
rewrites the SKILL.md frontmatter so the listing carries where it came from.

Only the stdlib plus PyYAML. Set GITHUB_TOKEN to lift the anonymous API rate
limit.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "catalog.yml"
SKILLS_DIR = ROOT / "skills"

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"

SKIPPED_DIRS = {"evals", "eval", "tests", "__tests__"}
LICENSE_NAMES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENCE", "LICENCE.md")

# The platform stores the SKILL.md body in the listing; this mirrors its cap.
MAX_BODY_CHARS = 50_000

# Upstream sections that only make sense inside the upstream repo: sponsored
# tool tables and links into sibling folders the vendored copy does not carry.
DROPPED_SECTIONS = ("## Tool Integrations",)
DROPPED_LINE_RE = re.compile(r"(\.\./)+tools/")

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.DOTALL)


def _get(url: str) -> bytes:
    headers = {"User-Agent": "skills-catalog-vendor"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read()


def _api(path: str) -> dict:
    return json.loads(_get(f"{API}{path}"))


def _split_source(source: str) -> tuple[str, str, str]:
    owner, repo, *rest = source.split("/")
    return owner, repo, "/".join(rest)


def _tree(owner: str, repo: str) -> tuple[str, list[dict]]:
    sha = _api(f"/repos/{owner}/{repo}/commits/HEAD")["sha"]
    tree = _api(f"/repos/{owner}/{repo}/git/trees/{sha}?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError(f"{owner}/{repo} tree is truncated; vendor by hand")
    return sha, [b for b in tree["tree"] if b["type"] == "blob"]


def _wanted(relative: str) -> bool:
    segments = relative.split("/")
    if any(s.startswith(".") for s in segments):
        return False
    return not any(s in SKIPPED_DIRS for s in segments[:-1])


def _find_license(blobs: list[dict], skill_path: str) -> str | None:
    candidates = [f"{skill_path}/{n}" for n in LICENSE_NAMES] + list(LICENSE_NAMES)
    paths = {b["path"] for b in blobs}
    return next((c for c in candidates if c in paths), None)


def _clean_markdown(text: str, label: str, *, drop_sections: bool) -> str:
    kept: list[str] = []
    dropping = False
    for line in text.split("\n"):
        if drop_sections and line.startswith("## "):
            dropping = line.strip() in DROPPED_SECTIONS
        if dropping or DROPPED_LINE_RE.search(line):
            continue
        kept.append(line)
    cleaned = "\n".join(kept).rstrip() + "\n"
    for match in re.finditer(r"\]\((\.\./[^)]+)\)", cleaned):
        print(f"  warning: {label} still links outside its folder: {match.group(1)}")
    return cleaned


def _clean_body(body: str, slug: str) -> str:
    cleaned = _clean_markdown(body, slug, drop_sections=True)
    if len(cleaned) > MAX_BODY_CHARS:
        print(f"  warning: {slug} body is {len(cleaned)} chars, over {MAX_BODY_CHARS}")
    return cleaned


def _rewrite_skill_md(
    text: str, entry: dict, owner: str, repo: str, path: str, sha: str
) -> str:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        raise ValueError(f"{entry['slug']}: upstream SKILL.md has no frontmatter")
    meta = yaml.safe_load(match.group(1)) or {}
    if meta.get("name") != entry["slug"]:
        raise ValueError(
            f"{entry['slug']}: upstream name is '{meta.get('name')}'; the "
            "catalog slug must match the SKILL.md name"
        )
    meta["license"] = entry.get("license") or meta.get("license") or "unknown"
    metadata = dict(meta.get("metadata") or {})
    metadata.update(
        {
            "source": f"{owner}/{repo}",
            "source_url": f"https://github.com/{owner}/{repo}/tree/{sha[:12]}/{path}",
            "upstream_commit": sha,
        }
    )
    meta["metadata"] = metadata
    frontmatter = yaml.safe_dump(
        meta, sort_keys=False, allow_unicode=True, width=100_000
    ).strip()
    body = _clean_body(match.group(2).lstrip("\n"), entry["slug"])
    return f"---\n{frontmatter}\n---\n\n{body}"


def vendor(entry: dict) -> None:
    slug = entry["slug"]
    owner, repo, path = _split_source(entry["source"])
    print(f"{slug} <- {owner}/{repo}/{path}")
    sha, blobs = _tree(owner, repo)
    prefix = f"{path}/"
    members = [b for b in blobs if b["path"].startswith(prefix)]
    if not members:
        raise RuntimeError(f"{slug}: nothing under {path} in {owner}/{repo}")

    # Fetch and rewrite into a staging folder beside skills/: an upstream file
    # that cannot be fetched or parsed must not cost the catalogue its copy of
    # the skill, which check.py and release.py then refuse to publish.
    staging = Path(tempfile.mkdtemp(prefix=f".{slug}.vendor-", dir=ROOT))
    try:
        for blob in members:
            relative = blob["path"][len(prefix) :]
            if not _wanted(relative):
                continue
            content = _get(f"{RAW}/{owner}/{repo}/{sha}/{blob['path']}")
            if relative == "SKILL.md":
                content = _rewrite_skill_md(
                    content.decode("utf-8"), entry, owner, repo, path, sha
                ).encode("utf-8")
            elif relative.endswith(".md"):
                content = _clean_markdown(
                    content.decode("utf-8"), f"{slug}/{relative}", drop_sections=False
                ).encode("utf-8")
            out = staging / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
            if blob.get("mode") == "100755":
                out.chmod(0o755)

        license_path = _find_license(blobs, path)
        if license_path:
            (staging / "LICENSE").write_bytes(
                _get(f"{RAW}/{owner}/{repo}/{sha}/{license_path}")
            )
        else:
            print(f"  warning: {slug}: no LICENSE file found in {owner}/{repo}")

        _replace(SKILLS_DIR / slug, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    count = sum(1 for p in (SKILLS_DIR / slug).rglob("*") if p.is_file())
    print(f"  {count} files at {sha[:12]}")


def _replace(target: Path, staged: Path) -> None:
    """Move a finished copy into place, keeping the previous one until it lands."""
    previous = target.with_name(f".{target.name}.previous")
    shutil.rmtree(previous, ignore_errors=True)
    if target.exists():
        target.rename(previous)
    try:
        staged.rename(target)
    except OSError:
        if previous.exists():
            previous.rename(target)
        raise
    shutil.rmtree(previous, ignore_errors=True)


def main(argv: list[str]) -> int:
    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    only = set(argv)
    for entry in catalog["skills"]:
        if entry["source"] == "platform":
            continue
        if only and entry["slug"] not in only:
            continue
        vendor(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

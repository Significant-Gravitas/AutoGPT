"""A catalog checkout for readers that run outside a deploy: the expert
style eval and roster-wide tests need the roster without publishing it.

``SKILLS_CATALOG_PATH`` wins, and with no repo configured the reader gets the
bundled catalog. A configured repo's ref is resolved to a commit and
downloaded once into the local cache, keyed by that commit, so a second
reader in the same session pays nothing. The resolution itself is one
GitHub API call, made once per process: a roster-wide test file would
otherwise make one per test, which the unauthenticated rate limit CI
runners share does not survive.
"""

import os
from pathlib import Path

from .skill_catalog_release import (
    CatalogSource,
    bundled_catalog,
    catalog_root,
    download_target,
    fetch_catalog,
    github_headers,
    local_revision,
    resolve_ref,
)

CACHE_DIR_ENV = "SKILLS_CATALOG_CACHE_DIR"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "autogpt" / "skills-catalog"
# Each points a reader at a catalog other than the bundled one.
_OVERRIDES = ("SKILLS_CATALOG_PATH", "SKILLS_CATALOG_REPO", "SKILLS_CATALOG_REF")


_resolved: dict[tuple[str, str], CatalogSource] = {}


def catalog_overridden() -> bool:
    """Whether this process reads a catalog other than the bundled one. Only
    then may a reader that cannot load it skip: the bundled catalog failing
    to load means a broken catalog edit, which its tests must catch."""
    return any(os.environ.get(name) for name in _OVERRIDES)


def catalog_checkout() -> CatalogSource:
    local = os.environ.get("SKILLS_CATALOG_PATH")
    if local:
        root = Path(local)
        return CatalogSource(
            repository=f"file:{root}", revision=local_revision(root), root=root
        )
    target = download_target(
        os.environ.get("SKILLS_CATALOG_REPO"), os.environ.get("SKILLS_CATALOG_REF")
    )
    if target is None:
        return bundled_catalog()
    known = _resolved.get(target)
    if known is not None and known.root.is_dir():
        return known
    source = _download(*target)
    _resolved[target] = source
    return source


def _download(repo: str, ref: str) -> CatalogSource:
    revision = resolve_ref(repo, ref, github_headers())
    cache = Path(os.environ.get(CACHE_DIR_ENV) or _DEFAULT_CACHE_DIR)
    into = cache / repo.replace("/", "__") / revision
    roots = [p for p in into.iterdir() if p.is_dir()] if into.is_dir() else []
    if len(roots) == 1:
        return CatalogSource(
            repository=repo, revision=revision, root=catalog_root(roots[0])
        )
    into.mkdir(parents=True, exist_ok=True)
    return fetch_catalog(into, repo=repo, ref=revision)

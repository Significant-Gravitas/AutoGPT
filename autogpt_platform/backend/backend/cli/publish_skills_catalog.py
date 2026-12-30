"""Publish the skills catalog into this environment's marketplace.

    poetry run publish-skills-catalog [--dry-run]
        [--path DIR | --repo OWNER/NAME [--ref REF]]

Runs right after ``prisma migrate deploy`` on every deploy, so an environment
serves the catalog bundled with the code it runs (``autogpt_platform/catalog``).
Idempotent: a second run against the same commit changes nothing. Rollback is
a revert, deployed like any other change, or a run against an older checkout
(``--path``).

``--path`` or ``SKILLS_CATALOG_PATH`` names another checkout, and ``--repo``
(with ``--ref``) downloads one from GitHub instead. See
:mod:`backend.api.features.store.skill_catalog_release` for the environment
variables and :mod:`backend.api.features.store.skill_catalog` for what a
publish does and does not touch.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import httpx

from backend.api.features.store.skill_catalog import (
    CatalogConflictError,
    publish_catalog,
)
from backend.api.features.store.skill_catalog_release import (
    CatalogError,
    CatalogSource,
    download_target,
    fetch_catalog,
    load_release,
    local_revision,
    resolve_catalog,
)
from backend.data import db as database

logger = logging.getLogger(__name__)

_DESCRIPTION = "Publish the skills catalog into this environment's marketplace."


def main() -> None:
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument(
        "--path", help="publish from this local checkout (also SKILLS_CATALOG_PATH)"
    )
    parser.add_argument(
        "--repo", help="GitHub repo, owner/name (also SKILLS_CATALOG_REPO)"
    )
    parser.add_argument(
        "--ref", help="branch, tag or commit of --repo (also SKILLS_CATALOG_REF)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report the plan without writing"
    )
    parser.add_argument(
        "--skip-experts",
        action="store_true",
        help="publish skills only; leave the expert roster templates alone",
    )
    parser.add_argument(
        "--skip-missing-preloads",
        action="store_true",
        help=(
            "install the roster even when its preload workflows have no store "
            "listing here (fresh self-hosted installs and previews); the "
            "missing workflows are skipped, not the experts"
        ),
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    sys.exit(asyncio.run(_run(args)))


async def _run(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="skills-catalog-") as tmp:
        try:
            source = _source(args, Path(tmp))
            loaded = load_release(source.root)
        except (CatalogError, httpx.HTTPError, OSError) as exc:
            # A bad checkout, no route to GitHub, or an unreadable path: say
            # so and stop before touching the database.
            print(f"error: {exc}", file=sys.stderr)
            return 2
        logger.info(
            f"Loaded {loaded.release_key} from {source.repository}@{source.revision[:12]}: "
            f"{len(loaded.packages)} packages, {len(loaded.experts)} experts"
        )
        await database.connect()
        try:
            summary = await publish_catalog(
                loaded,
                repository=source.repository,
                revision=source.revision,
                dry_run=args.dry_run,
                seed_experts=not args.skip_experts,
                skip_missing_preloads=args.skip_missing_preloads,
            )
        except CatalogConflictError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        finally:
            await database.disconnect()
    print(json.dumps(summary.model_dump(), indent=2))
    return 0


def _source(args: argparse.Namespace, into: Path) -> CatalogSource:
    if args.path:
        root = Path(args.path)
        return CatalogSource(
            repository=f"file:{root}", revision=local_revision(root), root=root
        )
    if args.repo or args.ref:
        target = download_target(
            args.repo or os.environ.get("SKILLS_CATALOG_REPO"),
            args.ref or os.environ.get("SKILLS_CATALOG_REF"),
        )
        if target is not None:
            return fetch_catalog(into, repo=target[0], ref=target[1])
    return resolve_catalog(into)


if __name__ == "__main__":
    main()

"""Publishing a library skill as a marketplace listing, and reviewing it.

A submission snapshots the creator's own package — the ``SKILL.md`` and every
file beside it — at submit time, so editing the library copy afterwards never
changes what installers get; only a new submission does. The live version stays
served throughout: approval is what promotes a pending version, and a rejection
leaves the shelf untouched.
"""

import datetime
import hashlib
import mimetypes

import prisma
import prisma.enums
import prisma.models

from backend.copilot.tools.skills import (
    ParsedSkill,
    SkillFile,
    parse_skill_markdown,
    read_user_skill_package,
    shared_refs,
    uses_shared_folder,
)
from backend.data.db import transaction
from backend.data.personal_scope import personal_org_ids
from backend.util.exceptions import NotFoundError, PreconditionFailed

from . import db as store_db
from . import skill_db, skill_model

_MAX_LICENSE_CHARS = 256
# Each pending version stores its own copy of the package until a reviewer
# answers it.
MAX_PENDING_SUBMISSIONS_PER_USER = 10


async def submit_skill(
    user_id: str,
    request: skill_model.SkillSubmissionRequest,
    *,
    organization_id: str | None = None,
) -> skill_model.SkillSubmission:
    """Create a pending version for the caller's library skill.

    Re-publishing an already-listed skill adds a version rather than editing
    the live one, so what the marketplace serves only changes on approval. A
    version still waiting for review is replaced instead, as an edit would.
    """
    slug = request.skill_name.strip().lower()
    await _require_profile(user_id)
    organization_id = await _named_or_personal(user_id, organization_id)
    # One bracketed read, after the refusals: the body and the files must be the
    # same version of the skill, and these are blob reads of up to 20 MiB.
    skill, files = await _read_library_package(
        user_id, slug, organization_id=organization_id
    )
    return await _create_pending_version(
        user_id, slug, request, skill, files, organization_id=organization_id
    )


async def submit_skill_package(
    user_id: str,
    request: skill_model.SkillSubmissionRequest,
    skill: ParsedSkill,
    files: list[SkillFile],
    *,
    organization_id: str | None = None,
) -> skill_model.SkillSubmission:
    """Create a pending version for a package that is not in a library.

    The preview seed publishes its synthetic creators' skills this way: they
    have no workspace to read from, and get the same listing and version rows
    as a library skill submitted through :func:`submit_skill`.
    """
    slug = request.skill_name.strip().lower()
    await _require_profile(user_id)
    _refuse_shared_files(skill)
    return await _create_pending_version(
        user_id,
        slug,
        request,
        skill,
        files,
        organization_id=await _named_or_personal(user_id, organization_id),
    )


async def _create_pending_version(
    user_id: str,
    slug: str,
    request: skill_model.SkillSubmissionRequest,
    skill: ParsedSkill,
    files: list[SkillFile],
    *,
    organization_id: str | None,
) -> skill_model.SkillSubmission:
    async with transaction() as tx:
        await lock_creator_submissions(tx, user_id)
        listing = await prisma.models.SkillListing.prisma(tx).find_unique(
            where={"slug": slug}
        )
        if listing is not None and (
            listing.owningUserId != user_id or listing.organizationId != organization_id
        ):
            raise PreconditionFailed(
                f"The marketplace slug '{slug}' is taken. Rename your skill "
                "and publish it again."
            )
        pending = await _pending_version(tx, listing.id) if listing else None
        if listing and pending:
            replaced = await _replace_pending_version(
                tx,
                pending.id,
                request,
                skill,
                files,
                request.changes_summary or pending.changesSummary,
            )
            if replaced:
                return skill_model.SkillSubmission.from_db(replaced, listing)
        await _ensure_pending_room(tx, user_id)
        if listing is None:
            listing = await prisma.models.SkillListing.prisma(tx).create(
                data={
                    "slug": slug,
                    "owningUserId": user_id,
                    "organizationId": organization_id,
                }
            )
        version = await prisma.models.SkillListingVersion.prisma(tx).create(
            data={
                "skillListingId": listing.id,
                "version": await _next_version(tx, listing.id),
                "name": skill.name,
                "description": skill.description,
                "body": skill.body,
                "triggers": list(skill.triggers),
                "categories": request.categories,
                "requiredProviders": request.required_providers,
                "sourceSkillSlug": slug,
                "license": _license_of(skill),
                "changesSummary": request.changes_summary or "Initial submission",
                "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
                "submittedAt": datetime.datetime.now(datetime.timezone.utc),
            }
        )
        await snapshot_version_files(version.id, files, tx)
    return skill_model.SkillSubmission.from_db(version, listing)


async def list_my_skill_submissions(
    user_id: str, *, organization_id: str | None = None
) -> list[skill_model.SkillSubmission]:
    listings = await prisma.models.SkillListing.prisma().find_many(
        where={
            "owningUserId": user_id,
            "organizationId": await _named_or_personal(user_id, organization_id),
            "isDeleted": False,
        },
        include={"Versions": True},
        order={"createdAt": "desc"},
    )
    return [
        skill_model.SkillSubmission.from_db(version, listing)
        for listing in listings
        for version in sorted(
            listing.Versions or [], key=lambda v: v.version, reverse=True
        )
        if not version.isDeleted
    ]


async def edit_skill_submission(
    user_id: str,
    skill_listing_version_id: str,
    request: skill_model.SkillSubmissionRequest,
    *,
    organization_id: str | None = None,
) -> skill_model.SkillSubmission:
    """Update a pending submission and re-snapshot the library skill.

    Only a pending version is editable — an approved one is what the
    marketplace serves, and a rejected one is a closed record.
    """
    organization_id = await _named_or_personal(user_id, organization_id)
    version, listing = await _owned_version(
        user_id, skill_listing_version_id, organization_id=organization_id
    )
    if version.submissionStatus != prisma.enums.SubmissionStatus.PENDING:
        raise PreconditionFailed("Only a pending submission can be edited")
    # The slug and sourceSkillSlug were fixed at submit time, so re-pointing the
    # edit at another skill would serve b's content under a's slug.
    slug = request.skill_name.strip().lower()
    if slug != listing.slug:
        raise PreconditionFailed(
            f"This submission publishes '{listing.slug}'. Publish '{slug}' as "
            "its own listing instead."
        )
    skill, files = await _read_library_package(
        user_id, slug, organization_id=organization_id
    )

    async with transaction() as tx:
        updated = await _replace_pending_version(
            tx,
            version.id,
            request,
            skill,
            files,
            request.changes_summary or version.changesSummary,
        )
    if updated is None:
        raise PreconditionFailed("Only a pending submission can be edited")
    return skill_model.SkillSubmission.from_db(updated, listing)


async def _replace_pending_version(
    tx: prisma.Prisma,
    skill_listing_version_id: str,
    request: skill_model.SkillSubmissionRequest,
    skill: ParsedSkill,
    files: list[SkillFile],
    changes_summary: str | None,
) -> prisma.models.SkillListingVersion | None:
    """Re-point a pending version at *skill* and its files; None when the
    version is no longer pending."""
    # PENDING in the WHERE, as in review_skill_submission: a verdict that lands
    # after the caller's check keeps the package it was given on.
    replaced = await prisma.models.SkillListingVersion.prisma(tx).update_many(
        where={
            "id": skill_listing_version_id,
            "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
        },
        data={
            "name": skill.name,
            "description": skill.description,
            "body": skill.body,
            "triggers": list(skill.triggers),
            "categories": request.categories,
            "requiredProviders": request.required_providers,
            "license": _license_of(skill),
            "changesSummary": changes_summary,
        },
    )
    if replaced == 0:
        return None
    await snapshot_version_files(skill_listing_version_id, files, tx)
    return await prisma.models.SkillListingVersion.prisma(tx).find_unique(
        where={"id": skill_listing_version_id}
    )


def _license_of(skill: ParsedSkill) -> str | None:
    value = skill.extra.get("license")
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("license must be a string")
    license_name = value.strip()
    if len(license_name) > _MAX_LICENSE_CHARS:
        raise ValueError(f"license must be ≤{_MAX_LICENSE_CHARS} chars")
    return license_name or None


async def review_skill_submission(
    skill_listing_version_id: str,
    *,
    is_approved: bool,
    reviewer_id: str,
    comments: str,
    internal_comments: str = "",
) -> skill_model.SkillSubmission:
    """Approve or reject a pending submission.

    Approval promotes this version to the one the marketplace serves; a
    rejection records the verdict and leaves the live version alone.
    """
    status = (
        prisma.enums.SubmissionStatus.APPROVED
        if is_approved
        else prisma.enums.SubmissionStatus.REJECTED
    )
    async with transaction() as tx:
        # PENDING sits in the WHERE so a second verdict cannot overwrite the
        # first; without it, re-approving a rejected version re-promotes it.
        reviewed = await prisma.models.SkillListingVersion.prisma(tx).update_many(
            where={
                "id": skill_listing_version_id,
                "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
            },
            data={
                "submissionStatus": status,
                "reviewerId": reviewer_id,
                "reviewComments": comments,
                "internalComments": internal_comments,
            },
        )
        updated = await prisma.models.SkillListingVersion.prisma(tx).find_unique(
            where={"id": skill_listing_version_id}, include={"SkillListing": True}
        )
        if updated is None or updated.SkillListing is None:
            raise NotFoundError(f"Submission #{skill_listing_version_id} not found")
        if reviewed == 0:
            raise PreconditionFailed("Only a pending submission can be reviewed")
        listing = updated.SkillListing
        if is_approved:
            listing = (
                await prisma.models.SkillListing.prisma(tx).update(
                    where={"id": listing.id},
                    data={"activeVersionId": updated.id, "hasApprovedVersion": True},
                )
                or listing
            )
    if is_approved and listing.owningUserId:
        await store_db.publish_creator_avatar(listing.owningUserId)
    return skill_model.SkillSubmission.from_db(updated, listing)


async def list_pending_skill_submissions() -> list[skill_model.SkillSubmission]:
    versions = await prisma.models.SkillListingVersion.prisma().find_many(
        where={
            "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
            "isDeleted": False,
            "SkillListing": {"is": {"isDeleted": False}},
        },
        include={"SkillListing": True},
        order={"createdAt": "asc"},
    )
    # In one query rather than per row: a reviewer sees what a package ships
    # without opening it, and the bytes stay behind the file route.
    files = await skill_db.file_meta_by_version([v.id for v in versions])
    return [
        skill_model.SkillSubmission.from_db(v, v.SkillListing, files.get(v.id, []))
        for v in versions
        if v.SkillListing is not None
    ]


async def snapshot_version_files(
    skill_listing_version_id: str,
    files: list[SkillFile],
    tx: prisma.Prisma | None = None,
) -> None:
    """Make *files* the version's package, replacing whatever it held.

    The bytes are copied rather than referenced, which is what lets the
    creator keep editing their library skill without moving the shelf.
    """
    await prisma.models.SkillListingFile.prisma(tx).delete_many(
        where={"skillListingVersionId": skill_listing_version_id}
    )
    if not files:
        return
    await prisma.models.SkillListingFile.prisma(tx).create_many(
        data=[
            {
                "skillListingVersionId": skill_listing_version_id,
                "relativePath": f.relative_path,
                "sizeBytes": f.size_bytes,
                "sha256": hashlib.sha256(f.content).hexdigest(),
                # What the workspace stored for it: `write_file` guesses from
                # the filename whenever the caller passes no type, as ours do.
                "mimeType": mimetypes.guess_type(f.relative_path)[0],
                "isExecutable": f.is_executable,
                "content": prisma.Base64.encode(f.content),
            }
            for f in files
        ]
    )


async def _read_library_package(
    user_id: str, slug: str, *, organization_id: str | None = None
) -> tuple[ParsedSkill, list[SkillFile]]:
    """The creator's skill as one consistent version — its parsed ``SKILL.md``
    and the files beside it, read together so a store landing between them
    cannot publish one version's body with another's files."""
    package = await read_user_skill_package(
        user_id, slug, organization_id=organization_id
    )
    skill = (
        parse_skill_markdown(package.skill_md, fallback_name=slug)
        if package is not None
        else None
    )
    if package is None or skill is None:
        raise NotFoundError(f"Skill '{slug}' is not in your library")
    _refuse_shared_files(skill)
    return skill, package.files


def _refuse_shared_files(skill: ParsedSkill) -> None:
    """A published version carries only the skill's own files, so one that
    lists shared files or points at ``../_shared/`` could not load elsewhere."""
    if shared_refs(skill.extra) or uses_shared_folder(skill.body):
        raise PreconditionFailed(
            "This skill uses shared files, which cannot be published yet. "
            "Copy those files into the skill, remove the 'shared' list and any "
            "'../_shared/' paths, and submit again."
        )


async def _owned_version(
    user_id: str, skill_listing_version_id: str, *, organization_id: str | None = None
) -> tuple[prisma.models.SkillListingVersion, prisma.models.SkillListing]:
    version = await prisma.models.SkillListingVersion.prisma().find_unique(
        where={"id": skill_listing_version_id}, include={"SkillListing": True}
    )
    if (
        version is None
        or version.SkillListing is None
        or version.SkillListing.owningUserId != user_id
        or version.SkillListing.organizationId != organization_id
    ):
        raise NotFoundError(f"Submission #{skill_listing_version_id} not found")
    return version, version.SkillListing


async def _pending_version(
    tx: prisma.Prisma, skill_listing_id: str
) -> prisma.models.SkillListingVersion | None:
    return await prisma.models.SkillListingVersion.prisma(tx).find_first(
        where={
            "skillListingId": skill_listing_id,
            "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
            "isDeleted": False,
        },
        order={"version": "desc"},
    )


async def _ensure_pending_room(tx: prisma.Prisma, user_id: str) -> None:
    pending = await prisma.models.SkillListingVersion.prisma(tx).count(
        where={
            "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
            "isDeleted": False,
            "SkillListing": {"is": {"owningUserId": user_id, "isDeleted": False}},
        }
    )
    if pending >= MAX_PENDING_SUBMISSIONS_PER_USER:
        raise PreconditionFailed(
            f"You have {pending} skills waiting for review, the most at once. "
            "Publish this one once a reviewer has answered one of them."
        )


async def lock_creator_submissions(tx: prisma.Prisma, user_id: str) -> None:
    """Serialize one creator's publishes, so two at once cannot both find no
    pending version, or both find room for one. The catalog takes it too
    before it moves one of the creator's listings."""
    # execute_raw, not query_raw: pg_advisory_xact_lock returns void.
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"skill-submissions:{user_id}",
    )


async def _next_version(tx, skill_listing_id: str) -> int:
    latest = await prisma.models.SkillListingVersion.prisma(tx).find_first(
        where={"skillListingId": skill_listing_id}, order={"version": "desc"}
    )
    return (latest.version + 1) if latest else 1


async def _named_or_personal(user_id: str, organization_id: str | None) -> str | None:
    """The organization a caller names, or for one naming none the person's
    personal organization: a listing with an owner always carries one (the
    database gives one written without it the personal one), so naming none
    reaches the personal one's."""
    if organization_id is not None:
        return organization_id
    personal = await personal_org_ids(user_id)
    return personal[0] if personal else None


async def _require_profile(user_id: str) -> None:
    profile = await prisma.models.Profile.prisma().find_unique(
        where={"userId": user_id}
    )
    if profile is None:
        raise PreconditionFailed(
            "User must create a Marketplace Profile before publishing a skill"
        )

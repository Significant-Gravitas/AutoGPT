import logging
from typing import Annotated

from autogpt_libs.auth import (
    RequestContext,
    get_request_context,
    get_user_id,
    requires_user,
)
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
    Security,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT

from backend.api.features.experts import experts_db
from backend.api.features.skill_zip import (
    MAX_ZIP_BYTES,
    package_from_zip,
    zip_from_package,
)
from backend.api.features.skills.model import (
    CopilotSharedFile,
    CopilotSkillDetail,
    CopilotSkillFile,
    CopilotSkillInfo,
    CopilotStoredSharedFile,
    UploadCopilotSkillRequest,
)
from backend.api.features.store.exceptions import VirusDetectedError, VirusScanError
from backend.copilot.tools.skill_shared import (
    SharedFileInUseError,
    SharedUsageUnavailableError,
    delete_shared_file,
    list_shared_files,
    store_shared_file,
)
from backend.copilot.tools.skills import (
    MAX_PACKAGE_FILE_BYTES,
    BuiltInSkillError,
    ParsedSkill,
    SkillFile,
    SkillLimitError,
    SkillNotFoundError,
    SkillPackageError,
    SkillVersionConflictError,
    SkillWriteLockError,
    delete_user_skill,
    get_default_skill_with_body,
    invocation_frontmatter,
    list_user_skill_files,
    list_user_skills,
    parse_skill_markdown,
    read_user_skill_package,
    read_user_skill_with_body,
    shared_refs,
    skill_folder,
    skill_markdown_error,
    store_user_skill,
)
from backend.data.entitlement import enforce_payment_paywall

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Security(requires_user)])


async def _require_skill_owner(
    user_id: str, expert_id: str | None, *, organization_id: str | None = None
) -> None:
    """A skill owner named on a REST call must be one of the caller's active
    experts; personal Otto (``None``) needs no check."""
    if expert_id is None:
        return
    if not await experts_db.owns_private_active_expert(
        user_id, expert_id, organization_id=organization_id
    ):
        raise HTTPException(
            status_code=HTTP_404_NOT_FOUND, detail=f"Expert '{expert_id}' not found"
        )


@router.get(
    path="",
    summary="List user-distilled copilot skills",
    operation_id="listCopilotSkills",
)
async def list_copilot_skills(
    user_id: Annotated[str, Security(get_user_id)],
    expert_id: str | None = Query(
        default=None,
        description="List this expert's own skills instead of personal Otto's.",
    ),
    ctx: RequestContext = Security(get_request_context),
) -> list[CopilotSkillInfo]:
    """Return the skills owned by personal Otto, or by one expert.

    Reuses :func:`backend.copilot.tools.skills.list_user_skills` so the
    library UI sees the exact same set the copilot ``<available_skills>``
    block surfaces, minus the built-in defaults (which are read-only and
    handled separately by the copilot runtime).
    """
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    skills = await list_user_skills(user_id, expert_id, organization_id=ctx.org_id)
    return [
        CopilotSkillInfo(
            name=s.name,
            description=s.description,
            triggers=list(s.triggers),
            origin=s.origin,
            update=s.update,
            argument_hint=s.extra.get("argument-hint"),
            user_invocable=s.extra.get("user-invocable") is not False,
        )
        for s in skills
    ]


@router.post(
    dependencies=[Depends(enforce_payment_paywall)],
    path="",
    summary="Upload a copilot skill from a SKILL.md file",
    operation_id="uploadCopilotSkill",
    status_code=201,
    responses={
        400: {"description": "Malformed SKILL.md or validation error"},
        409: {"description": "Per-user skill limit reached"},
    },
)
async def upload_copilot_skill(
    user_id: Annotated[str, Security(get_user_id)],
    body: UploadCopilotSkillRequest,
    expert_id: str | None = Query(
        default=None, description="Store the skill as this expert's own."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> CopilotSkillInfo:
    """Create a user-distilled skill from an uploaded ``SKILL.md`` file.

    Parses the canonical frontmatter + body, then reuses
    :func:`backend.copilot.tools.skills.store_user_skill` so an uploaded skill
    is validated, capped, and persisted exactly like one the copilot distils
    via ``store_skill``.  Malformed files return 400, the per-expert cap returns
    409, and an existing slug is overwritten (upsert).
    """
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    parsed = await _parse_uploaded_skill(
        body.content,
        "File is not a valid SKILL.md — expected YAML frontmatter with "
        "'name' and 'description' followed by a markdown body.",
    )
    stored = await _store_uploaded_skill(
        user_id, parsed, expert_id=expert_id, organization_id=ctx.org_id
    )
    invocation = invocation_frontmatter(parsed.extra)
    return CopilotSkillInfo(
        name=stored.name,
        description=stored.description,
        triggers=list(stored.triggers),
        argument_hint=invocation.get("argument-hint"),
        user_invocable=invocation.get("user-invocable") is not False,
    )


@router.post(
    dependencies=[Depends(enforce_payment_paywall)],
    path="/package",
    summary="Upload a copilot skill as a zipped package",
    operation_id="uploadCopilotSkillPackage",
    status_code=201,
    responses={
        400: {"description": "Unreadable archive, or a malformed SKILL.md or path"},
        409: {"description": "Per-user skill limit reached"},
        413: {"description": "Archive, file or file count over the package limit"},
    },
)
async def upload_copilot_skill_package(
    user_id: Annotated[str, Security(get_user_id)],
    file: UploadFile,
    expert_id: str | None = Query(
        default=None, description="Store the skill as this expert's own."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> CopilotSkillInfo:
    """Create a skill from a zipped package — a root ``SKILL.md`` plus the
    files beside it.

    The zip is transport only: it is unpacked here and stored as the skill's
    folder, so the model reaches ``scripts/`` and ``references/`` by path
    exactly as it does for a package copied from another skill.
    """
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    data = await _read_upload(file, MAX_ZIP_BYTES)
    try:
        package = await run_in_threadpool(package_from_zip, data)
    except SkillPackageError as exc:
        raise HTTPException(status_code=413 if exc.over_limit else 400, detail=str(exc))
    parsed = await _parse_uploaded_skill(
        package.skill_md,
        "The archive's SKILL.md is not valid — expected YAML frontmatter "
        "with 'name' and 'description' followed by a markdown body.",
    )
    stored = await _store_uploaded_skill(
        user_id,
        parsed,
        expert_id=expert_id,
        files=package.files,
        organization_id=ctx.org_id,
    )
    invocation = invocation_frontmatter(parsed.extra)
    return CopilotSkillInfo(
        name=stored.name,
        description=stored.description,
        triggers=list(stored.triggers),
        argument_hint=invocation.get("argument-hint"),
        user_invocable=invocation.get("user-invocable") is not False,
    )


async def _parse_uploaded_skill(text: str, invalid_detail: str) -> ParsedSkill:
    """Parse an uploaded SKILL.md on a worker thread, or answer 400 naming the
    frontmatter limit it broke, else ``invalid_detail``."""
    parsed = await run_in_threadpool(parse_skill_markdown, text)
    if parsed is not None:
        return parsed
    detail = await run_in_threadpool(skill_markdown_error, text)
    raise HTTPException(status_code=400, detail=detail or invalid_detail)


async def _store_uploaded_skill(
    user_id: str,
    parsed: ParsedSkill,
    *,
    expert_id: str | None,
    files: list[SkillFile] | None = None,
    organization_id: str | None = None,
) -> ParsedSkill:
    """Persist a parsed upload, mapping each refusal to its status: 409 at the
    per-expert cap or when the write could not be ordered, 413 over a package
    limit, 400 for anything malformed."""
    try:
        return await store_user_skill(
            user_id,
            expert_id=expert_id,
            name=parsed.name,
            description=parsed.description,
            body=parsed.body,
            triggers=list(parsed.triggers),
            version=parsed.version,
            extra=parsed.extra,
            files=files,
            version_origin="imported",
            actor_user_id=user_id,
            summary="Uploaded by owner",
            organization_id=organization_id,
        )
    except (SkillLimitError, SkillWriteLockError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (VirusDetectedError, VirusScanError) as exc:
        logger.warning(f"[skills] virus scan rejected an uploaded skill: {exc}")
        raise HTTPException(
            status_code=400, detail="Skill content rejected by virus scan"
        )
    except SkillPackageError as exc:
        raise HTTPException(status_code=413 if exc.over_limit else 400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload with an early abort, so a body over the cap is refused
    without ever being held whole."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(64 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Archive is larger than the {max_bytes}-byte limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


# Shared files. ``_shared`` can never be a skill slug (slugs start with a
# letter or digit), so these paths cannot be mistaken for ``/{name}``; they are
# declared first so ``GET /_shared`` is matched here.
@router.get(
    path="/_shared",
    summary="List the shared files skills can point at",
    operation_id="listCopilotSharedFiles",
)
async def list_copilot_shared_files(
    user_id: Annotated[str, Security(get_user_id)],
    expert_id: str | None = Query(
        default=None,
        description="List this expert's shared files instead of personal Otto's.",
    ),
    ctx: RequestContext = Security(get_request_context),
) -> list[CopilotSharedFile]:
    """Every shared file of one owner and the skills that use it. Shared files
    belong to the owner whose skills use them: another expert's, or another
    user's, are never listed."""
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    return [
        CopilotSharedFile(**f.model_dump())
        for f in await list_shared_files(
            user_id, expert_id=expert_id, organization_id=ctx.org_id
        )
    ]


@router.put(
    dependencies=[Depends(enforce_payment_paywall)],
    path="/_shared/{path:path}",
    summary="Create or replace a shared file",
    operation_id="putCopilotSharedFile",
    responses={
        400: {"description": "Unusable path, or content a skill may not hold"},
        409: {"description": "Could not be ordered with another skill change"},
        413: {"description": "File or file count over the limit"},
    },
)
async def put_copilot_shared_file(
    user_id: Annotated[str, Security(get_user_id)],
    file: UploadFile,
    path: str = Path(..., description="Path the skills list the file by"),
    is_executable: bool = Query(default=False, description="Mark it runnable."),
    expert_id: str | None = Query(
        default=None, description="Store it as this expert's shared file."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> CopilotStoredSharedFile:
    """Store one file once; every skill that lists it sees the new content the
    next time it loads."""
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    data = await _read_upload(file, MAX_PACKAGE_FILE_BYTES)
    try:
        stored = await store_shared_file(
            user_id,
            path,
            data,
            is_executable=is_executable,
            expert_id=expert_id,
            organization_id=ctx.org_id,
        )
    except SkillPackageError as exc:
        raise HTTPException(status_code=413 if exc.over_limit else 400, detail=str(exc))
    except (VirusDetectedError, VirusScanError) as exc:
        logger.warning(f"[skills] virus scan rejected a shared file: {exc}")
        raise HTTPException(
            status_code=400, detail="Skill content rejected by virus scan"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except SkillWriteLockError as exc:
        raise HTTPException(status_code=HTTP_409_CONFLICT, detail=str(exc))
    return CopilotStoredSharedFile(**stored.model_dump())


@router.delete(
    path="/_shared/{path:path}",
    summary="Delete a shared file",
    operation_id="deleteCopilotSharedFile",
    responses={
        404: {"description": "Shared file not found"},
        409: {"description": "Skills still use it, or the delete was not ordered"},
        503: {"description": "Which skills use it could not be checked"},
    },
)
async def delete_copilot_shared_file(
    user_id: Annotated[str, Security(get_user_id)],
    path: str = Path(..., description="Path of the shared file"),
    expert_id: str | None = Query(
        default=None, description="Delete this expert's shared file."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> dict[str, str]:
    """Delete a shared file. A file a skill still lists is refused with 409
    naming those skills, so none is left unable to load."""
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    try:
        deleted = await delete_shared_file(
            user_id, path, expert_id=expert_id, organization_id=ctx.org_id
        )
    except SkillPackageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except SkillNotFoundError as exc:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail=str(exc))
    except (SharedFileInUseError, SkillWriteLockError) as exc:
        raise HTTPException(status_code=HTTP_409_CONFLICT, detail=str(exc))
    except SharedUsageUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {"path": deleted}


@router.get(
    path="/{name}",
    summary="Read a single copilot skill with its full SKILL.md body",
    operation_id="readCopilotSkill",
    responses={404: {"description": "Skill not found"}},
)
async def read_copilot_skill(
    user_id: Annotated[str, Security(get_user_id)],
    name: str = Path(..., description="Slug of the skill to read"),
    expert_id: str | None = Query(
        default=None, description="Read this expert's own copy of the skill."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> CopilotSkillDetail:
    """Return full SKILL.md content (name, description, triggers, body)
    for the library UI's expand-to-view dialog.

    Built-in default skills are returned with ``is_default=True`` so the
    UI can hide destructive affordances; missing user skills return 404.
    """
    slug = name.strip().lower()
    try:
        default = get_default_skill_with_body(slug)
    except OSError:
        # Don't leak the on-disk path; operators trace via server logs.
        logger.exception("[skills] failed to load default skill body for %s", slug)
        raise HTTPException(
            status_code=500,
            detail="Failed to load default skill body",
        )
    if default is not None:
        return CopilotSkillDetail(
            name=default.name,
            description=default.description,
            triggers=list(default.triggers),
            body=default.body,
            is_default=True,
        )

    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    parsed = await read_user_skill_with_body(
        user_id, slug, expert_id=expert_id, organization_id=ctx.org_id
    )
    if parsed is None:
        raise HTTPException(
            status_code=HTTP_404_NOT_FOUND, detail=f"Skill '{slug}' not found"
        )
    prefix = f"{skill_folder(expert_id)}/{slug}/"
    return CopilotSkillDetail(
        name=parsed.name,
        description=parsed.description,
        triggers=list(parsed.triggers),
        body=parsed.body,
        version=parsed.version,
        is_default=False,
        shared=list(shared_refs(parsed.extra)),
        files=[
            CopilotSkillFile(
                path=f.path.removeprefix(prefix),
                size_bytes=f.size_bytes,
                is_executable=f.is_executable,
            )
            for f in await list_user_skill_files(
                user_id, slug, expert_id=expert_id, organization_id=ctx.org_id
            )
        ],
    )


@router.get(
    path="/{name}/package",
    summary="Download a copilot skill as a zipped package",
    operation_id="downloadCopilotSkillPackage",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/zip": {"schema": {"type": "string", "format": "binary"}}
            },
            "description": "The skill folder as a zip archive",
        },
        404: {"description": "Skill not found"},
    },
)
async def download_copilot_skill_package(
    user_id: Annotated[str, Security(get_user_id)],
    name: str = Path(..., description="Slug of the skill to download"),
    expert_id: str | None = Query(
        default=None, description="Download this expert's own copy of the skill."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> Response:
    """Return the skill's whole folder as a zip — ``SKILL.md`` at the root,
    siblings at their relative paths, executable bits preserved — so a
    download re-uploads to the same tree.

    Built-in defaults are single on-disk files and are not downloadable here;
    GET ``/skills/{name}`` serves their body.
    """
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    slug = name.strip().lower()
    try:
        package = await read_user_skill_package(
            user_id, slug, expert_id=expert_id, organization_id=ctx.org_id
        )
    except SkillPackageError as exc:
        raise HTTPException(status_code=413 if exc.over_limit else 400, detail=str(exc))
    if package is None:
        raise HTTPException(
            status_code=HTTP_404_NOT_FOUND, detail=f"Skill '{slug}' not found"
        )
    return Response(
        content=await run_in_threadpool(zip_from_package, package),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}.zip"'},
    )


@router.delete(
    path="/{name}",
    summary="Delete a user-distilled copilot skill",
    operation_id="deleteCopilotSkill",
)
async def delete_copilot_skill(
    user_id: Annotated[str, Security(get_user_id)],
    name: str = Path(..., description="Slug of the skill to delete"),
    expert_id: str | None = Query(
        default=None, description="Delete this expert's own copy of the skill."
    ),
    ctx: RequestContext = Security(get_request_context),
) -> dict[str, str]:
    """Delete a user-distilled skill by slug.

    Built-in defaults are not user-deletable — attempting to delete one
    returns 400.  Missing skills return 404 so the UI can reconcile a
    stale list.  409 means the delete could not be ordered with another
    change to the owner's skills; nothing was deleted, so try again.
    """
    await _require_skill_owner(user_id, expert_id, organization_id=ctx.org_id)
    try:
        slug = await delete_user_skill(
            user_id, name, expert_id=expert_id, organization_id=ctx.org_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except BuiltInSkillError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except SkillNotFoundError as exc:
        raise HTTPException(status_code=HTTP_404_NOT_FOUND, detail=str(exc))
    except (SkillWriteLockError, SkillVersionConflictError) as exc:
        raise HTTPException(status_code=HTTP_409_CONFLICT, detail=str(exc))
    return {"name": slug}

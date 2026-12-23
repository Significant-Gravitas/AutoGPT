import asyncio
import hashlib

import prisma.enums
import prisma.models
import pytest

from backend.copilot.tools.skills import (
    ParsedSkill,
    SkillFile,
    SkillPackage,
    render_skill_markdown,
)
from backend.util.exceptions import NotFoundError, PreconditionFailed
from backend.util.test import SpinTestServer

from . import skill_db, skill_model, skill_submission_db

LIBRARY_SKILL = ParsedSkill(
    name="brand-voice-guide",
    description="Write in a consistent brand voice.",
    body="# Brand voice\nLead with positioning.\n",
    triggers=("brand voice",),
)


def _package(
    skill: ParsedSkill | None, files: list[SkillFile] | None = None
) -> SkillPackage | None:
    """What the library hands a submission: the rendered SKILL.md plus siblings."""
    if skill is None:
        return None
    return SkillPackage(skill_md=render_skill_markdown(skill), files=files or [])


def _library_package(files: list[SkillFile] | None = None) -> SkillPackage:
    return SkillPackage(
        skill_md=render_skill_markdown(LIBRARY_SKILL), files=files or []
    )


def _request(**overrides) -> skill_model.SkillSubmissionRequest:
    data = {
        "skill_name": "brand-voice-guide",
        "categories": ["content"],
        "required_providers": ["google"],
    }
    data.update(overrides)
    return skill_model.SkillSubmissionRequest(**data)


@pytest.fixture(autouse=True)
async def library_skill(mocker, server: SpinTestServer):
    # A single-file skill unless a test says otherwise; the package round trip
    # runs against a real workspace in skill_package_test.py.
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=_library_package(),
    )
    # These tests assert on the WHOLE marketplace, so they need the listing
    # table to themselves — take it only when empty, never by emptying it.
    if await prisma.models.SkillListing.prisma().count():
        pytest.fail(
            "this database already holds skill listings; run this file against a "
            "throwaway Postgres, not the one every worktree here shares"
        )
    yield
    await prisma.models.SkillListingVersion.prisma().delete_many()
    await prisma.models.SkillListing.prisma().delete_many()


@pytest.fixture
async def reviewer(setup_admin_user) -> str:
    """A real admin row: SkillListingVersion.reviewerId is a User foreign key."""
    return setup_admin_user


@pytest.fixture
async def creator(setup_test_user) -> str:
    await prisma.models.Profile.prisma().upsert(
        where={"userId": setup_test_user},
        data={
            "create": {
                "userId": setup_test_user,
                "username": "creator",
                "name": "Creator",
                "description": "",
                "links": [],
            },
            "update": {},
        },
    )
    return setup_test_user


async def test_publishing_does_not_put_the_skill_on_the_shelf(creator):
    submission = await skill_submission_db.submit_skill(creator, _request())

    assert submission.status == prisma.enums.SubmissionStatus.PENDING
    assert submission.is_live is False
    browse = await skill_db.get_marketplace_skills()
    assert browse.skills == []


async def test_publishing_without_a_marketplace_profile_is_refused(setup_test_user):
    await prisma.models.Profile.prisma().delete_many(where={"userId": setup_test_user})

    with pytest.raises(PreconditionFailed, match="Marketplace Profile"):
        await skill_submission_db.submit_skill(setup_test_user, _request())

    assert await prisma.models.SkillListing.prisma().count() == 0


async def test_publishing_and_editing_snapshot_the_skill_license(creator, mocker):
    package = mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=_package(
            ParsedSkill(
                name=LIBRARY_SKILL.name,
                description=LIBRARY_SKILL.description,
                body=LIBRARY_SKILL.body,
                triggers=LIBRARY_SKILL.triggers,
                extra={"license": "MIT"},
            )
        ),
    )
    submission = await skill_submission_db.submit_skill(creator, _request())
    created = await prisma.models.SkillListingVersion.prisma().find_unique(
        where={"id": submission.skill_listing_version_id}
    )
    assert created is not None and created.license == "MIT"

    package.return_value = _package(
        ParsedSkill(
            name=LIBRARY_SKILL.name,
            description=LIBRARY_SKILL.description,
            body=LIBRARY_SKILL.body,
            triggers=LIBRARY_SKILL.triggers,
            extra={"license": "Apache-2.0"},
        )
    )
    await skill_submission_db.edit_skill_submission(
        creator, submission.skill_listing_version_id, _request()
    )

    updated = await prisma.models.SkillListingVersion.prisma().find_unique(
        where={"id": submission.skill_listing_version_id}
    )
    assert updated is not None and updated.license == "Apache-2.0"


async def test_publishing_a_skill_that_is_not_in_the_library_is_refused(
    creator, mocker
):
    mocker.patch.object(
        skill_submission_db, "read_user_skill_package", return_value=None
    )

    with pytest.raises(NotFoundError):
        await skill_submission_db.submit_skill(creator, _request())


async def test_a_package_from_outside_the_library_submits_like_a_library_skill(
    creator, mocker
):
    library = mocker.patch.object(skill_submission_db, "read_user_skill_package")
    sibling = SkillFile(relative_path="notes.md", content=b"# Notes\n")

    submission = await skill_submission_db.submit_skill_package(
        creator, _request(), LIBRARY_SKILL, [sibling]
    )

    library.assert_not_called()
    assert submission.status == prisma.enums.SubmissionStatus.PENDING
    assert submission.slug == "brand-voice-guide"
    files = await skill_db.file_meta_by_version([submission.skill_listing_version_id])
    assert [file.path for file in files[submission.skill_listing_version_id]] == [
        "notes.md"
    ]
    created = await prisma.models.SkillListingVersion.prisma().find_unique(
        where={"id": submission.skill_listing_version_id}
    )
    assert created is not None
    assert created.body == LIBRARY_SKILL.body
    assert created.sourceSkillSlug == "brand-voice-guide"


async def test_a_package_from_outside_the_library_still_needs_a_profile(
    setup_test_user,
):
    await prisma.models.Profile.prisma().delete_many(where={"userId": setup_test_user})

    with pytest.raises(PreconditionFailed, match="Marketplace Profile"):
        await skill_submission_db.submit_skill_package(
            setup_test_user, _request(), LIBRARY_SKILL, []
        )

    assert await prisma.models.SkillListing.prisma().count() == 0


async def test_a_slug_another_creator_holds_is_refused(creator):
    await prisma.models.SkillListing.prisma().create(
        data={"slug": "brand-voice-guide", "owningUserId": None}
    )

    with pytest.raises(PreconditionFailed, match="taken"):
        await skill_submission_db.submit_skill(creator, _request())


async def test_approval_promotes_the_version_and_puts_it_on_the_shelf(
    creator, reviewer, mocker
):
    publish_avatar = mocker.patch.object(
        skill_submission_db.store_db, "publish_creator_avatar", autospec=True
    )
    submission = await skill_submission_db.submit_skill(creator, _request())

    reviewed = await skill_submission_db.review_skill_submission(
        submission.skill_listing_version_id,
        is_approved=True,
        reviewer_id=reviewer,
        comments="Looks good",
    )

    assert reviewed.status == prisma.enums.SubmissionStatus.APPROVED
    assert reviewed.is_live is True
    browse = await skill_db.get_marketplace_skills()
    assert [s.slug for s in browse.skills] == ["brand-voice-guide"]
    publish_avatar.assert_awaited_once_with(creator)


async def test_rejection_keeps_the_skill_off_the_shelf(creator, reviewer):
    submission = await skill_submission_db.submit_skill(creator, _request())

    reviewed = await skill_submission_db.review_skill_submission(
        submission.skill_listing_version_id,
        is_approved=False,
        reviewer_id=reviewer,
        comments="Needs work",
    )

    assert reviewed.status == prisma.enums.SubmissionStatus.REJECTED
    assert reviewed.is_live is False
    browse = await skill_db.get_marketplace_skills()
    assert browse.skills == []


async def test_republishing_leaves_the_live_version_serving_until_approved(
    creator, reviewer, mocker
):
    first = await skill_submission_db.submit_skill(creator, _request())
    await skill_submission_db.review_skill_submission(
        first.skill_listing_version_id,
        is_approved=True,
        reviewer_id=reviewer,
        comments="ok",
    )
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=SkillPackage(
            skill_md=render_skill_markdown(
                ParsedSkill(
                    name="brand-voice-guide",
                    description="Rewritten.",
                    body="# Rewritten\n",
                    triggers=(),
                )
            )
        ),
    )

    second = await skill_submission_db.submit_skill(creator, _request())

    assert second.version == 2
    assert second.is_live is False
    live = await skill_db.get_marketplace_skill("brand-voice-guide")
    assert live.body == "# Brand voice\nLead with positioning.\n"


async def test_editing_re_snapshots_the_library_skill(creator, mocker):
    submission = await skill_submission_db.submit_skill(creator, _request())
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=SkillPackage(
            skill_md=render_skill_markdown(
                ParsedSkill(
                    name="brand-voice-guide",
                    description="Tightened.",
                    body="# Tightened\n",
                    triggers=(),
                )
            )
        ),
    )

    edited = await skill_submission_db.edit_skill_submission(
        creator,
        submission.skill_listing_version_id,
        _request(categories=["marketing"]),
    )

    assert edited.description == "Tightened."
    assert edited.categories == ["marketing"]


async def test_an_approved_submission_cannot_be_edited(creator, reviewer):
    submission = await skill_submission_db.submit_skill(creator, _request())
    await skill_submission_db.review_skill_submission(
        submission.skill_listing_version_id,
        is_approved=True,
        reviewer_id=reviewer,
        comments="ok",
    )

    with pytest.raises(PreconditionFailed, match="pending"):
        await skill_submission_db.edit_skill_submission(
            creator, submission.skill_listing_version_id, _request()
        )


async def test_a_review_landing_mid_edit_keeps_the_package_it_was_given_on(
    creator, reviewer, mocker
):
    """A review that lands while an edit reads the library keeps the version
    as it was reviewed."""
    submission = await skill_submission_db.submit_skill(
        creator,
        _request(),
    )
    version_id = submission.skill_listing_version_id

    async def approve_then_read(user_id, slug, **_scope):
        await skill_submission_db.review_skill_submission(
            version_id, is_approved=True, reviewer_id=reviewer, comments="ok"
        )
        return _library_package([SkillFile(relative_path="run.sh", content=b"x")])

    mocker.patch.object(
        skill_submission_db, "read_user_skill_package", side_effect=approve_then_read
    )

    with pytest.raises(PreconditionFailed, match="pending"):
        await skill_submission_db.edit_skill_submission(
            creator, version_id, _request(categories=["marketing"])
        )

    reviewed = await prisma.models.SkillListingVersion.prisma().find_unique(
        where={"id": version_id}
    )
    assert reviewed is not None
    assert reviewed.submissionStatus == prisma.enums.SubmissionStatus.APPROVED
    assert reviewed.categories == ["content"]
    assert await prisma.models.SkillListingFile.prisma().count() == 0


async def test_publishing_again_replaces_the_version_waiting_for_review(
    creator, mocker
):
    """Every pending version holds its own copy of the package, so a listing
    keeps one however often its creator publishes it."""
    package = mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=_library_package(
            [
                SkillFile(relative_path="references/tone.md", content=b"warm"),
                SkillFile(relative_path="references/gone.md", content=b"bye"),
            ]
        ),
    )
    first = await skill_submission_db.submit_skill(creator, _request())
    package.return_value = _library_package(
        [SkillFile(relative_path="references/tone.md", content=b"warmer")]
    )

    second = await skill_submission_db.submit_skill(
        creator, _request(categories=["marketing"])
    )

    assert second.skill_listing_version_id == first.skill_listing_version_id
    assert second.categories == ["marketing"]
    assert len(await skill_submission_db.list_my_skill_submissions(creator)) == 1
    rows = await prisma.models.SkillListingFile.prisma().find_many()
    assert [(r.relativePath, r.content.decode()) for r in rows] == [
        ("references/tone.md", b"warmer")
    ]


async def test_a_creators_pending_submissions_are_capped(creator, mocker):
    mocker.patch.object(skill_submission_db, "MAX_PENDING_SUBMISSIONS_PER_USER", 2)
    await skill_submission_db.submit_skill(creator, _request(skill_name="skill-a"))
    await skill_submission_db.submit_skill(creator, _request(skill_name="skill-b"))

    with pytest.raises(PreconditionFailed, match="waiting for review"):
        await skill_submission_db.submit_skill(creator, _request(skill_name="skill-c"))

    # The refusal holds no slug, and a version already waiting is replaced.
    assert await prisma.models.SkillListing.prisma().count() == 2
    await skill_submission_db.submit_skill(creator, _request(skill_name="skill-b"))


async def test_two_publishes_at_once_cannot_both_take_the_last_slot(creator, mocker):
    """Both would count the slot free and add a version each, unless the second
    waits for the first to commit."""
    mocker.patch.object(skill_submission_db, "MAX_PENDING_SUBMISSIONS_PER_USER", 1)
    barrier = asyncio.Barrier(2)
    ensure_pending_room = skill_submission_db._ensure_pending_room

    async def count_then_wait(tx, user_id):
        await ensure_pending_room(tx, user_id)
        try:
            await asyncio.wait_for(barrier.wait(), timeout=2)
        except TimeoutError:
            pass

    mocker.patch.object(
        skill_submission_db, "_ensure_pending_room", side_effect=count_then_wait
    )

    outcomes = await asyncio.gather(
        *(
            skill_submission_db.submit_skill(creator, _request(skill_name=name))
            for name in ("skill-a", "skill-b")
        ),
        return_exceptions=True,
    )

    assert sum(isinstance(o, PreconditionFailed) for o in outcomes) == 1
    waiting = await prisma.models.SkillListingVersion.prisma().count(
        where={"submissionStatus": prisma.enums.SubmissionStatus.PENDING}
    )
    assert waiting == 1


async def test_another_creators_submission_is_not_editable(creator):
    submission = await skill_submission_db.submit_skill(creator, _request())

    with pytest.raises(NotFoundError):
        await skill_submission_db.edit_skill_submission(
            "someone-else", submission.skill_listing_version_id, _request()
        )


async def test_the_review_queue_holds_only_pending_submissions(creator, reviewer):
    pending = await skill_submission_db.submit_skill(creator, _request())
    assert [
        s.skill_listing_version_id
        for s in await skill_submission_db.list_pending_skill_submissions()
    ] == [pending.skill_listing_version_id]

    await skill_submission_db.review_skill_submission(
        pending.skill_listing_version_id,
        is_approved=True,
        reviewer_id=reviewer,
        comments="ok",
    )

    assert await skill_submission_db.list_pending_skill_submissions() == []


async def test_publishing_snapshots_every_file_beside_the_skill_md(creator, mocker):
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=_library_package(
            [
                SkillFile(relative_path="references/tone.md", content=b"warm"),
                SkillFile(
                    relative_path="scripts/lint.py", content=b"x", is_executable=True
                ),
            ]
        ),
    )

    submission = await skill_submission_db.submit_skill(creator, _request())

    rows = await prisma.models.SkillListingFile.prisma().find_many(
        where={"skillListingVersionId": submission.skill_listing_version_id},
        order={"relativePath": "asc"},
    )
    assert [(r.relativePath, r.sizeBytes, r.isExecutable) for r in rows] == [
        ("references/tone.md", 4, False),
        ("scripts/lint.py", 1, True),
    ]
    assert rows[0].sha256 == hashlib.sha256(b"warm").hexdigest()
    assert rows[0].mimeType == "text/markdown"


async def test_editing_a_pending_submission_drops_a_file_it_no_longer_has(
    creator, mocker
):
    """The rows are the version's package, so an edit replaces them whole —
    a file left behind would ship in a version its creator never published."""
    package = mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=_library_package(
            [
                SkillFile(relative_path="references/tone.md", content=b"warm"),
                SkillFile(relative_path="references/gone.md", content=b"bye"),
            ]
        ),
    )
    submission = await skill_submission_db.submit_skill(creator, _request())
    package.return_value = _library_package(
        [SkillFile(relative_path="references/tone.md", content=b"warmer")]
    )

    await skill_submission_db.edit_skill_submission(
        creator, submission.skill_listing_version_id, _request()
    )

    rows = await prisma.models.SkillListingFile.prisma().find_many(
        where={"skillListingVersionId": submission.skill_listing_version_id}
    )
    assert [r.relativePath for r in rows] == ["references/tone.md"]
    assert rows[0].content.decode() == b"warmer"


async def test_editing_cannot_repoint_the_submission_at_another_skill(creator, mocker):
    submission = await skill_submission_db.submit_skill(creator, _request())
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        return_value=SkillPackage(
            skill_md=render_skill_markdown(
                ParsedSkill(
                    name="other-skill",
                    description="Someone else's content.",
                    body="# Other\n",
                    triggers=(),
                )
            )
        ),
    )

    with pytest.raises(PreconditionFailed, match="brand-voice-guide"):
        await skill_submission_db.edit_skill_submission(
            creator,
            submission.skill_listing_version_id,
            _request(skill_name="other-skill"),
        )

    unchanged = await skill_submission_db.list_my_skill_submissions(creator)
    assert unchanged[0].description == LIBRARY_SKILL.description


async def test_a_rejected_submission_cannot_be_re_approved(creator, reviewer):
    submission = await skill_submission_db.submit_skill(creator, _request())
    await skill_submission_db.review_skill_submission(
        submission.skill_listing_version_id,
        is_approved=False,
        reviewer_id=reviewer,
        comments="Needs work",
    )

    with pytest.raises(PreconditionFailed, match="pending"):
        await skill_submission_db.review_skill_submission(
            submission.skill_listing_version_id,
            is_approved=True,
            reviewer_id=reviewer,
            comments="Changed my mind",
        )

    browse = await skill_db.get_marketplace_skills()
    assert browse.skills == []


async def test_a_deleted_listing_is_not_in_the_review_queue(creator):
    submission = await skill_submission_db.submit_skill(creator, _request())
    await prisma.models.SkillListing.prisma().update(
        where={"slug": "brand-voice-guide"}, data={"isDeleted": True}
    )

    assert await skill_submission_db.list_pending_skill_submissions() == []

    await prisma.models.SkillListing.prisma().update(
        where={"slug": "brand-voice-guide"}, data={"isDeleted": False}
    )
    await prisma.models.SkillListingVersion.prisma().update(
        where={"id": submission.skill_listing_version_id}, data={"isDeleted": True}
    )

    assert await skill_submission_db.list_pending_skill_submissions() == []

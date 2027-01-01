import json

import pytest
from pydantic import ValidationError
from pytest_mock import MockerFixture

from backend.api.features.experts import avatar_sources
from backend.api.features.experts.avatar_catalog import DEFAULT_AVATAR_URL
from backend.api.features.experts.models import (
    EXPERT_DAY_ONE_MAX_ITEMS,
    EXPERT_IDENTITY_MAX_LENGTH,
    Expert,
    ExpertDayOneItem,
    ExpertSkillsUpdate,
    ExpertSoulFieldsPatch,
    ExpertSoulUpdate,
    RaiseAttachment,
    VoiceSample,
    decode_day_one,
    decode_voice_preferences,
    encode_day_one,
    encode_voice_preferences,
    validate_avatar_url,
)
from backend.copilot.tools.skills import MAX_SKILLS_PER_EXPERT
from backend.util.settings import Settings


def test_soul_update_strips_optional_fields():
    soul = ExpertSoulUpdate(
        name="  Mara  ",
        identity="  You are Mara.  ",
        voice_preferences="   ",
        boundaries="  Ask before sending.  ",
    )

    assert soul.name == "Mara"
    assert soul.identity == "You are Mara."
    # Whitespace-only optional fields collapse to "", so the prompt builder
    # falls back to "Not specified." instead of emitting blank sections.
    assert soul.voice_preferences == ""
    assert soul.boundaries == "Ask before sending."


@pytest.mark.parametrize("field", ["name", "identity"])
def test_soul_update_rejects_blank_required_fields(field: str):
    payload = {
        "name": "Mara",
        "identity": "You are Mara.",
        "voice_preferences": "",
        "boundaries": "",
        field: "   ",
    }

    with pytest.raises(ValidationError):
        ExpertSoulUpdate(**payload)


def test_encode_decode_voice_preferences_round_trips():
    samples = [
        VoiceSample(label="Punchy", text="Ship it."),
        VoiceSample(label="Warm", text="Let's start with a story."),
    ]

    description, decoded = decode_voice_preferences(
        encode_voice_preferences("Clear and direct.", samples)
    )

    assert description == "Clear and direct."
    assert decoded == samples


def test_decode_plain_string_returns_it_with_no_samples():
    # A hired copy stores the user's plain-text pick, never the envelope.
    description, samples = decode_voice_preferences("Warm, concise, and direct.")

    assert description == "Warm, concise, and direct."
    assert samples == []


def test_decode_empty_string_is_empty():
    assert decode_voice_preferences("") == ("", [])


def test_decode_non_envelope_json_degrades_to_plain_string():
    # Valid JSON without the sample envelope shape is treated as a plain value
    # rather than raising.
    description, samples = decode_voice_preferences('{"foo": "bar"}')

    assert description == '{"foo": "bar"}'
    assert samples == []


@pytest.mark.parametrize(
    ("raw", "expected_description"),
    [
        # One malformed template row must degrade, never fail template
        # listing or hiring.
        ('{"description": "x", "samples": null}', ""),
        ('{"description": "x", "samples": "not-a-list"}', ""),
        ('{"description": "x", "samples": [{"label": 1, "text": null}]}', "x"),
        ('{"description": 42, "samples": []}', ""),
        ('{"description": null, "samples": []}', ""),
    ],
)
def test_decode_malformed_envelope_degrades_without_raising(
    raw: str, expected_description: str
):
    assert decode_voice_preferences(raw) == (expected_description, [])


def test_decode_mixed_sample_list_keeps_only_valid_samples():
    raw = json.dumps(
        {
            "description": "Clear and direct.",
            "samples": [
                {"label": "Punchy", "text": "Ship it."},
                {"label": 1, "text": None},
                "not-an-object",
                {"label": "Warm"},
            ],
        }
    )

    description, samples = decode_voice_preferences(raw)

    assert description == "Clear and direct."
    assert samples == [VoiceSample(label="Punchy", text="Ship it.")]


def test_day_one_round_trips_stripped():
    items = [
        ExpertDayOneItem(
            title="  Social listening  ",
            description=" Tracks mentions. ",
            timing=" first scan · 1 hr ",
        )
    ]

    encoded = encode_day_one(items)

    assert encoded == [
        {
            "title": "Social listening",
            "description": "Tracks mentions.",
            "timing": "first scan · 1 hr",
        }
    ]
    assert decode_day_one(encoded) == items


def test_day_one_caps_at_three_rows():
    row = ExpertDayOneItem(title="Row")

    assert len(encode_day_one([row] * EXPERT_DAY_ONE_MAX_ITEMS)) == 3
    with pytest.raises(ValidationError):
        encode_day_one([row] * (EXPERT_DAY_ONE_MAX_ITEMS + 1))
    assert Expert.model_json_schema()["properties"]["day_one"]["maxItems"] == 3


def test_day_one_item_rejects_a_blank_title():
    with pytest.raises(ValidationError):
        ExpertDayOneItem(title="   ")


@pytest.mark.parametrize(
    "raw",
    [None, "not a list", [{"title": ""}], [{"title": "Row"}] * 4],
)
def test_decode_day_one_hides_malformed_values(raw: object):
    assert decode_day_one(raw) == []


def test_raise_attachment_strips_id():
    attachment = RaiseAttachment(kind="workflow", source="library", id="  agent-1  ")
    assert attachment.id == "agent-1"


def test_raise_attachment_rejects_blank_id():
    with pytest.raises(ValidationError):
        RaiseAttachment(kind="skill", source="library", id="   ")


def test_raise_attachment_strips_before_length_bounds():
    # The trim runs ahead of max_length, so padding around a full-length id
    # cannot push it over the limit.
    padded = f"  {'a' * 100}  "

    attachment = RaiseAttachment(kind="skill", source="library", id=padded)

    assert attachment.id == "a" * 100


def test_raise_attachment_blank_id_reports_the_blank_message():
    # Whitespace satisfies min_length, so the blank check must own the error.
    with pytest.raises(ValidationError) as error:
        RaiseAttachment(kind="skill", source="library", id="   ")

    assert "Attachment id must not be blank" in str(error.value)


def test_raise_attachment_rejects_non_string_id():
    # The "before" validator hands a non-str through so Pydantic still owns
    # the type error.
    with pytest.raises(ValidationError):
        RaiseAttachment.model_validate({"kind": "skill", "source": "library", "id": 7})


def test_soul_update_strips_before_length_bounds():
    padded_name = f"  {'n' * 100}  "
    padded_identity = f"  {'i' * EXPERT_IDENTITY_MAX_LENGTH}  "

    soul = ExpertSoulUpdate(
        name=padded_name,
        identity=padded_identity,
        voice_preferences="",
        boundaries="",
    )

    assert soul.name == "n" * 100
    assert soul.identity == "i" * EXPERT_IDENTITY_MAX_LENGTH


def test_soul_patch_strips_before_length_bounds():
    patch = ExpertSoulFieldsPatch(identity=f"  {'i' * EXPERT_IDENTITY_MAX_LENGTH}  ")

    assert patch.identity == "i" * EXPERT_IDENTITY_MAX_LENGTH


def test_soul_patch_leaves_omitted_fields_none():
    patch = ExpertSoulFieldsPatch()

    assert patch.identity is None
    assert patch.voice_preferences is None
    assert patch.boundaries is None


_UPLOADED = "/api/store/submissions/media/user-1/images/a1b2.png"
_ON_DISK = "/api/store/media/user-1/images/a1b2.png"


def _site(mocker: MockerFixture, frontend: str, platform: str) -> None:
    config = Settings().config.model_copy(
        update={"frontend_base_url": frontend, "platform_base_url": platform}
    )
    mocker.patch.object(avatar_sources, "settings", mocker.Mock(config=config))


@pytest.fixture
def own_site(mocker: MockerFixture) -> None:
    _site(mocker, "https://app.example.com", "https://api.example.com/platform")


# The frontend draws the same list: `sources.test.ts`.
@pytest.mark.parametrize(
    ("frontend", "platform", "saved", "refused"),
    [
        pytest.param(
            "https://app.example.com",
            "https://api.example.com",
            [
                _UPLOADED,
                f"/api/proxy{_UPLOADED}",
                f"https://app.example.com{_UPLOADED}",
                f"https://api.example.com{_UPLOADED}",
            ],
            [f"/_agpt{_UPLOADED}", f"https://api.example.com/api/proxy{_UPLOADED}"],
            id="hosted",
        ),
        pytest.param(
            "http://localhost:3000",
            "http://localhost:8006",
            [f"http://localhost:8006{_ON_DISK}", _ON_DISK, f"/api/proxy{_ON_DISK}"],
            [f"http://localhost:8007{_ON_DISK}", "http://localhost:8006/a.png"],
            id="compose",
        ),
        pytest.param(
            "https://home.example.com",
            "https://home.example.com/_agpt",
            [f"https://home.example.com/_agpt{_ON_DISK}", f"/_agpt{_ON_DISK}"],
            [
                f"/other{_ON_DISK}",
                f"/_agpt/api/store/skills/a/files{_ON_DISK}",
                "/_agpt/experts/maria.svg",
            ],
            id="single container",
        ),
        pytest.param(
            "https://app.example.com",
            "https://api.example.com/platform",
            [f"https://api.example.com/platform{_ON_DISK}", _ON_DISK],
            [
                f"https://api.example.com{_ON_DISK}",
                f"/platform{_ON_DISK}",
                "https://api.example.com/platform/experts/maria.svg",
            ],
            id="API in a folder",
        ),
    ],
)
def test_an_upload_is_saved_at_the_address_each_setup_gives_it(
    frontend: str,
    platform: str,
    saved: list[str],
    refused: list[str],
    mocker: MockerFixture,
):
    _site(mocker, frontend, platform)

    assert [validate_avatar_url(url) for url in saved] == saved
    for url in refused:
        with pytest.raises(ValueError):
            validate_avatar_url(url)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("   ", None),
        ("  https://cdn.example.com/a.png  ", "https://cdn.example.com/a.png"),
        ("/experts/maria.svg", "/experts/maria.svg"),
        (DEFAULT_AVATAR_URL, DEFAULT_AVATAR_URL),
        (_UPLOADED, _UPLOADED),
        # Names a browser reads though IDNA doesn't allow them.
        ("https://image_cdn.example/a.png", "https://image_cdn.example/a.png"),
        ("https://b\u00fccher_1.example/a.png", "https://b\u00fccher_1.example/a.png"),
        ("https://[2001:db8::1]/a.png", "https://[2001:db8::1]/a.png"),
    ],
)
def test_validate_avatar_url_accepts_https_and_relative_paths(
    value: str | None, expected: str | None, own_site: None
):
    assert validate_avatar_url(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        # Plaintext http would fetch the avatar unencrypted.
        "http://cdn.example.com/a.png",
        # Browsers read "\" as "/" for special schemes, so these look
        # site-relative but resolve to a third-party origin.
        "/\\tracker.example/avatar.png",
        "https:/\\tracker.example/avatar.png",
        # Tab/CR/LF are stripped by the URL parser, turning this into
        # "//evil.example/x.png" — protocol-relative to another origin.
        "/\t/evil.example/x.png",
        "//evil.example/x.png",
        "javascript:alert(1)",
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
        "ftp://example.com/x.png",
        # https with no host is not fetchable from our origin.
        "https:///a.png",
        "https://",
        "https://name:word@cdn.example.com/a.png",
        # An address here that isn't a picture we keep.
        "/a.png",
        "/api/store/media/user-1/videos/a.mp4",
        "/experts/maria.svg?size=2",
        "/experts/../a.png",
        "/experts/maria",
        "https://app.example.com/a.png",
        "https://APP.example.com.:443/a.png",
        "https://app%2eexample.com/a.png",
        "https://\uff41pp.example.com/a.png",
        "https://app\u3002example.com/a.png",
        "https://ap\u00adp.example.com/a.png",
        # No browser reads this host, so it isn't taken for another site's.
        "https://xn--a.example.com/a.png",
        "https://api.example.com/docs",
        "https://api.example.com/platform/docs",
        "https://app.example.com/platform/experts/maria.svg",
        f"https://app.example.com{_UPLOADED}?size=2",
        f"https://app.example.com{_UPLOADED};extra",
        f"{_UPLOADED};extra",
    ],
)
def test_validate_avatar_url_rejects_unsafe_values(value: str, own_site: None):
    with pytest.raises(ValueError):
        validate_avatar_url(value)


def test_skill_list_bound_matches_the_per_expert_cap():
    """``ExpertSkillsUpdate`` cannot import the cap (circular import), so the
    literal it carries is pinned here to the constant the folder enforces."""
    bound = next(
        m.max_length
        for m in ExpertSkillsUpdate.model_fields["skills"].metadata
        if getattr(m, "max_length", None) is not None
    )
    assert bound == MAX_SKILLS_PER_EXPERT

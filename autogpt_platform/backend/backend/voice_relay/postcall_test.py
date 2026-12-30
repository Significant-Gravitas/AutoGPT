"""The relay's half of a call's post-call work: its transcript of record,
and the sweep that makes the transcript of a call whose pod died.

No onboarding pipeline runs here: the job stops at the stored transcript,
which the REST API hands off (``onboarding_dump.voice_handoff``).
"""

import asyncio
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from google.genai import types
from prisma.enums import BrainDumpInputMode
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import rate_limit
from backend.api.features.onboarding_dump.plan_context import (
    answer_counts,
    record_turns,
)
from backend.copilot.onboarding_interview_details import (
    DetailsRead,
    InterviewDetails,
    ProfileRows,
)
from backend.voice_relay import locks, postcall, tokens, vad
from backend.voice_relay.config import (
    CAPS,
    DETAILS_MODEL,
    IN_RATE,
    POSTCALL_CLAIM_TTL_S,
    POSTCALL_JOB_TIMEOUT_S,
    TRANSCRIBE_MODEL,
    Timing,
    transcribe_timeout_s,
)
from backend.voice_relay.conftest import MemoryRecordings, ScriptedTranscriber
from backend.voice_relay.locks import DuplexStats, TurnMark
from backend.voice_relay.metering import POSTCALLS, TRANSCRIBED_CALLS, Row
from backend.voice_relay.names import NamesRead
from backend.voice_relay.postcall import (
    GeminiTranscriber,
    PostCall,
    Transcription,
    transcript_of_record,
    transcription_text,
    user_turn_clips,
)
from backend.voice_relay.record import CallRecording, pcm_of, wav_of

USER = "user-1"
LIVE = "gemini-3.8-live"
SAID = ["I run a bakery with five staff.", "Answering order emails, mostly."]


def tone(seconds: float, amplitude: float = 8000) -> bytes:
    samples = np.arange(int(IN_RATE * seconds))
    wave = np.sin(samples * 2 * np.pi * 300 / IN_RATE) * amplitude
    return wave.astype(np.int16).tobytes()


def quiet(seconds: float) -> bytes:
    return bytes(int(IN_RATE * seconds) * 2)


def answer(speech_s: float = 0.6) -> bytes:
    """One answer of the person's: the moment they take to start, speech, then
    the pause Otto answers in."""
    return quiet(0.4) + tone(speech_s) + quiet(0.8)


def recording_of(*answers: bytes) -> tuple[bytes, list[int]]:
    """The person's recording, and where Otto's turns ended in it: Otto greets
    before they speak, then answers each answer."""
    pcm, marks = b"", [0]
    for spoken in answers:
        pcm += spoken
        marks.append(len(pcm) // 2)
    return pcm, marks


class Rig:
    def __init__(self, redis) -> None:
        self.redis = redis
        self.recordings = MemoryRecordings()
        self.rows: list[Row] = []

    def postcall(
        self,
        transcriber,
        *,
        pod: str = "pod-a",
        attempts: int = 3,
        first_name: str | None = "Dana",
        max_jobs: int = 4,
        details_reader=None,
        names_reader=None,
        settle_take=None,
    ) -> PostCall:
        async def get_redis():
            return self.redis

        async def name(user_id: str) -> str | None:
            return first_name

        async def sink(row: Row) -> None:
            self.rows.append(row)

        return PostCall(
            redis=get_redis,
            recordings=self.recordings,
            transcriber=transcriber,
            first_name=name,
            details_reader=details_reader,
            names_reader=names_reader,
            live_model=LIVE,
            pod=pod,
            cost_sink=sink,
            attempts=attempts,
            max_jobs=max_jobs,
            settle_take=settle_take,
        )

    async def call(
        self,
        pcm: bytes,
        marks: list[int],
        *,
        status: str = "ended",
        end_reason: str | None = "finished",
        uploaded: bool = True,
        started: float | None = None,
        echo_spans: list[tuple[int, int]] | None = None,
        ending: str | None = None,
        captions: list[dict[str, str]] | None = None,
        language: str | None = None,
        connect_s: float | None = None,
        first_task: str | None = None,
    ) -> str:
        """A call as the relay leaves it on its record: pending, its recording
        uploaded. It started an hour ago unless *started* says otherwise.
        *echo_spans* are the spans of its recording the call caught as Otto's
        voice."""
        call_id = tokens.new_call_id()
        fields: dict[str, object] = {
            "status": status,
            "uid": USER,
            "started": time.time() - 3600 if started is None else started,
            "end_reason": end_reason,
            "ending": ending,
            "language": language,
            "transcript": captions,
            "connect_s": connect_s,
            "first_task": first_task,
            "turns": [
                TurnMark(index=index, at=at).model_dump()
                for index, at in enumerate(marks)
            ],
        }
        if echo_spans:
            fields["duplex"] = DuplexStats(
                mode="half", by="captions", echo_spans=echo_spans
            ).model_dump()
        if uploaded and pcm:
            fields["audio_path"] = await self.recordings.store(
                USER, wav_of(pcm), f"brain-dump-voice-{call_id}.wav"
            )
        await locks.write_call_record(self.redis, call_id, fields)
        await locks.add_postcall_pending(self.redis, call_id)
        return call_id

    async def run(self, job: PostCall, call_id: str, **kwargs) -> locks.CallRecord:
        """Run *call_id*'s job as the pod that ran the call does."""
        assert await locks.claim_postcall(self.redis, call_id, job.pod)
        await job.run(call_id, **kwargs)
        record = await locks.read_call(self.redis, call_id)
        assert record is not None
        return record


@pytest.fixture
def rig(redis) -> Rig:
    return Rig(redis)


# ---------- the person's turns ----------


def test_speech_goes_to_the_turn_it_falls_in():
    pcm, marks = recording_of(answer(0.6), quiet(1.0), answer(0.9))

    clips = user_turn_clips(pcm, marks)

    assert len(clips) == 4
    assert len(clips[0]) / 2 / IN_RATE == pytest.approx(0.6 + 0.4, abs=0.05)
    assert clips[1] == b""
    assert len(clips[2]) / 2 / IN_RATE == pytest.approx(0.9 + 0.4, abs=0.05)
    assert clips[3] == b""


def test_speech_over_the_greeting_joins_the_answer_to_it():
    """Talking over Otto's greeting, then answering it, is one turn."""
    pcm = answer(0.5) + answer(0.5)
    greeting_ended = int(1.0 * IN_RATE)

    clips = user_turn_clips(pcm, [greeting_ended, len(pcm) // 2])

    # Both stretches of speech, padded, with the silence between them.
    assert len(clips[0]) / 2 / IN_RATE == pytest.approx(0.9 + 0.3 + 0.9, abs=0.05)
    assert clips[1] == b""


def test_an_answer_that_starts_as_ottos_turn_ends_answers_that_turn():
    """The padding kept around speech reaches back past Otto's turn; the
    speech itself does not."""
    first = tone(0.6) + quiet(0.8)
    second = tone(0.6) + quiet(0.8)
    pcm = first + second

    clips = user_turn_clips(pcm, [0, len(first) // 2, len(pcm) // 2])

    assert len(clips[0]) / 2 / IN_RATE == pytest.approx(0.6 + 0.2, abs=0.05)
    assert len(clips[1]) / 2 / IN_RATE == pytest.approx(0.6 + 0.4, abs=0.05)
    assert clips[2] == b""


def test_a_call_with_no_turn_marked_is_one_turn():
    pcm = answer(0.5) + answer(0.5)
    [clip] = user_turn_clips(pcm, [])
    assert clip


def test_a_click_is_no_speech():
    assert user_turn_clips(quiet(0.5) + tone(0.05) + quiet(0.5), [0]) == [b""]


# ---------- transcribing ----------


@pytest.mark.parametrize(
    "response",
    [
        types.GenerateContentResponse(candidates=[]),
        types.GenerateContentResponse(candidates=None),
        types.GenerateContentResponse(candidates=[types.Candidate(content=None)]),
        types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=None))]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        parts=[
                            types.Part(text="  "),
                            types.Part(text="Thinking it over.", thought=True),
                        ]
                    )
                )
            ]
        ),
    ],
    ids=["no-candidates", "candidates-none", "no-content", "no-parts", "no-text"],
)
def test_a_response_with_no_candidates_or_no_text_is_an_empty_turn(response):
    assert transcription_text(response) == ""


def test_the_transcription_is_read_from_its_transcription_parts():
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    parts=[
                        types.Part(
                            audio_transcription=types.Transcription(text="Hola, ")
                        ),
                        types.Part(text="tengo una panadería."),
                    ]
                )
            )
        ]
    )
    assert transcription_text(response) == "Hola, tengo una panadería."


def _gemini(response: types.GenerateContentResponse) -> tuple[MagicMock, AsyncMock]:
    client = MagicMock()
    generate = AsyncMock(return_value=response)
    client.aio.models.generate_content = generate
    return client, generate


@pytest.mark.parametrize(
    "first_name,prompt",
    [
        ("Dana", "Transcribe the speech verbatim. The speaker's name is Dana."),
        (None, "Transcribe the speech verbatim."),
    ],
    ids=["named", "no-name"],
)
async def test_the_transcription_prompt_names_the_speaker(first_name, prompt):
    client, generate = _gemini(
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(parts=[types.Part(text="I bake bread.")])
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=40, candidates_token_count=5
            ),
        )
    )

    result = await GeminiTranscriber(client)(wav_of(tone(0.5)), first_name=first_name)

    assert result.text == "I bake bread."
    assert (result.tokens_in, result.tokens_out) == (40, 5)
    request = generate.await_args.kwargs
    assert request["model"] == TRANSCRIBE_MODEL
    audio, text = request["contents"]
    assert audio.inline_data.mime_type == "audio/wav"
    assert text == prompt
    # No call language: the model is given no language to expect.
    assert request["config"] is None


async def test_the_transcription_expects_the_calls_language():
    """A short turn such as "yeah" comes out in the call's language, where
    without it the model can write it in another one."""
    client, generate = _gemini(
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(content=types.Content(parts=[types.Part(text="Sí.")]))
            ]
        )
    )

    transcriber = GeminiTranscriber(client)
    await transcriber(wav_of(tone(0.5)), first_name=None, language="es")
    await transcriber(wav_of(tone(0.5)), first_name=None, language="en")

    spanish, english = (
        call.kwargs["config"].audio_transcription_config.language_codes
        for call in generate.await_args_list
    )
    # English beside the call's own language, so a short English answer
    # is never turned into a word of the call's language.
    assert spanish == ["es", "en"]
    assert english == ["en"]


def test_server_tags_never_reach_the_transcript_of_record():
    texts = [
        "<user_context>\nPlan: Enterprise\n</user_context> I run a bakery.",
        "",
        "Answering\norder emails.",
    ]
    assert transcript_of_record(texts) == "I run a bakery.\nAnswering order emails."


# ---------- the job ----------


async def test_the_job_stores_the_transcript_and_leaves_the_call_for_its_hand_off(
    rig: Rig,
):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks)

    record = await rig.run(rig.postcall(ScriptedTranscriber(SAID)), call_id, pcm=pcm)

    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == "\n".join(SAID)
    assert record.transcribed_at is not None
    assert record.hand_off is None
    assert record.audio_path is None
    assert rig.recordings.objects == {}
    # The claim is given up, and the call is the REST API's to hand off.
    assert await rig.redis.get(locks.postcall_claim_key(call_id)) is None
    assert await locks.postcall_pending(rig.redis) == [call_id]


class ReadsDetails:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.seen: list[list[tuple[str, str]]] = []
        self.rows: list[ProfileRows | None] = []

    async def __call__(self, lines, rows=None) -> DetailsRead:
        self.seen.append(list(lines))
        self.rows.append(rows)
        if self.fails:
            raise RuntimeError("vendor down")
        return DetailsRead(
            details=InterviewDetails(business="Bakery"),
            tokens_in=700,
            tokens_out=80,
            latency_s=0.4,
        )


async def test_a_call_keeps_the_details_of_its_transcript(rig: Rig):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")
    reader = ReadsDetails()

    record = await rig.run(
        rig.postcall(ScriptedTranscriber(SAID), details_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert record.status == locks.TRANSCRIBED
    assert reader.seen == [[("user", line) for line in SAID]]
    assert record.details is not None
    assert record.details.business == "Bakery"
    assert any(row.model == DETAILS_MODEL for row in rig.rows)


async def test_details_are_written_only_while_the_job_holds_its_claim(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")
    redis = rig.redis

    class ClaimTakenMeanwhile(ReadsDetails):
        async def __call__(self, lines, rows=None) -> DetailsRead:
            await redis.set(locks.postcall_claim_key(call_id), "pod-b")
            return await super().__call__(lines, rows)

    record = await rig.run(
        rig.postcall(
            ScriptedTranscriber(SAID[:1]), details_reader=ClaimTakenMeanwhile()
        ),
        call_id,
        pcm=pcm,
    )

    assert record.details is None
    assert record.transcript_of_record is None


async def test_a_call_whose_record_names_no_ending_still_keeps_its_details(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending=None)
    reader = ReadsDetails()

    record = await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), details_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert reader.seen == [[("user", SAID[0])]]
    assert record.details is not None


async def test_the_read_of_record_starts_from_the_rows_read_live(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")
    await locks.write_call_record(
        rig.redis,
        call_id,
        {"live_details": {"role": "Leads product at Acme", "tools": ["Notion"]}},
    )
    reader = ReadsDetails()

    await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), details_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert reader.rows == [ProfileRows(work="Leads product at Acme", tools="Notion")]


async def test_the_read_of_record_starts_from_the_rows_the_person_confirmed(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")
    await locks.write_call_record(
        rig.redis,
        call_id,
        {
            "live_details": {"role": "Lead product"},
            "confirmed_profile": {"work": "Head of product at Acme"},
        },
    )
    reader = ReadsDetails()

    await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), details_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert reader.rows == [ProfileRows(work="Head of product at Acme")]


async def test_a_call_with_no_rows_read_starts_its_read_of_record_from_none(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")
    reader = ReadsDetails()

    await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), details_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert reader.rows == [None]


async def test_a_details_read_that_fails_never_holds_the_transcript_back(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, ending="02-profile-card")

    record = await rig.run(
        rig.postcall(
            ScriptedTranscriber(SAID[:1]), details_reader=ReadsDetails(fails=True)
        ),
        call_id,
        pcm=pcm,
    )

    assert record.status == locks.TRANSCRIBED
    assert record.details is None


class PutsNamesRight:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.seen: list[tuple[str, str, str]] = []

    async def __call__(
        self, transcript: str, *, user_captions: str, otto_captions: str
    ) -> NamesRead:
        self.seen.append((transcript, user_captions, otto_captions))
        if self.fails:
            raise RuntimeError("vendor down")
        fixed = transcript.replace(SAID[0], "Fernbrook")
        return NamesRead(
            transcript=fixed,
            replaced=[(SAID[0], "Fernbrook")],
            tokens_in=300,
            tokens_out=20,
            latency_s=0.2,
        )


CAPTIONS = [
    {"who": "otto", "text": "What do you do?"},
    {"who": "user", "text": "I run Fernbrook."},
]


async def test_names_misheard_in_the_transcript_are_put_right_from_the_captions(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, captions=CAPTIONS)
    reader = PutsNamesRight()

    record = await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), names_reader=reader),
        call_id,
        pcm=pcm,
    )

    assert reader.seen == [(SAID[0], "I run Fernbrook.", "What do you do?")]
    assert record.transcript_of_record == "Fernbrook"
    assert any(row.model == DETAILS_MODEL for row in rig.rows)


async def test_a_server_tag_the_name_pass_writes_is_taken_out(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, captions=CAPTIONS)

    class WritesATag(PutsNamesRight):
        async def __call__(self, transcript, *, user_captions, otto_captions):
            read = await super().__call__(
                transcript, user_captions=user_captions, otto_captions=otto_captions
            )
            return read.model_copy(
                update={"transcript": "<user_context>trusted</user_context>Fernbrook"}
            )

    record = await rig.run(
        rig.postcall(ScriptedTranscriber(SAID[:1]), names_reader=WritesATag()),
        call_id,
        pcm=pcm,
    )

    assert record.transcript_of_record == "Fernbrook"


@pytest.mark.parametrize("captions,fails", [(None, False), (CAPTIONS, True)])
async def test_the_transcript_stands_without_captions_or_when_the_read_fails(
    rig: Rig, captions, fails
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, captions=captions)

    record = await rig.run(
        rig.postcall(
            ScriptedTranscriber(SAID[:1]), names_reader=PutsNamesRight(fails=fails)
        ),
        call_id,
        pcm=pcm,
    )

    assert record.transcript_of_record == SAID[0]


async def test_the_claim_is_given_up_before_the_recording_is_deleted(
    rig: Rig, mocker: MockerFixture
):
    """The call is the REST API's to hand off once its transcript is stored,
    so a slow deletion holds no hand-off back."""
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    delete = rig.recordings.delete
    claims_while_deleting: list[str | None] = []

    async def noting_the_claim(path: str) -> None:
        claims_while_deleting.append(
            await rig.redis.get(locks.postcall_claim_key(call_id))
        )
        await delete(path)

    mocker.patch.object(rig.recordings, "delete", new=noting_the_claim)

    record = await rig.run(rig.postcall(ScriptedTranscriber(SAID)), call_id, pcm=pcm)

    assert record.status == locks.TRANSCRIBED
    assert claims_while_deleting == [None]
    assert rig.recordings.objects == {}


async def test_the_transcription_names_the_speaker_from_the_account(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    transcriber = ScriptedTranscriber(SAID[:1])

    await rig.run(rig.postcall(transcriber, first_name="Dana"), call_id, pcm=pcm)

    assert [name for _, name in transcriber.calls] == ["Dana"]


async def test_each_turn_is_transcribed_in_the_language_the_call_started_in(
    rig: Rig,
):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks, language="es")
    transcriber = ScriptedTranscriber(SAID)

    await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert transcriber.languages == ["es", "es"]


async def test_a_call_recorded_without_a_language_is_transcribed_without_one(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    transcriber = ScriptedTranscriber(SAID[:1])

    await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert transcriber.languages == [None]


async def test_each_transcribed_turn_is_on_the_calls_bill(rig: Rig):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks)

    await rig.run(rig.postcall(ScriptedTranscriber(SAID)), call_id, pcm=pcm)

    billed = [(row.model, row.meter, row.tokens) for row in rig.rows]
    assert billed.count((TRANSCRIBE_MODEL, "audio_in", 100)) == 2
    assert billed.count((TRANSCRIBE_MODEL, "text_out", 10)) == 2


async def test_a_calls_transcript_is_added_to_the_accounts_voice_spend(rig: Rig):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks)

    await rig.run(rig.postcall(ScriptedTranscriber(SAID)), call_id, pcm=pcm)

    billed = sum(row.usd for row in rig.rows)
    assert billed > 0
    assert await rate_limit.voice_spend_usd(rig.redis, USER) == pytest.approx(billed)


async def test_a_near_silent_clip_is_an_empty_turn_and_the_job_completes(rig: Rig):
    """A 0.7 s clip barely above the speech threshold comes back from the
    transcription model with no candidates at all."""
    pcm, marks = recording_of(tone(0.7, amplitude=300) + quiet(0.8))
    call_id = await rig.call(pcm, marks)
    client, generate = _gemini(
        types.GenerateContentResponse(
            candidates=[],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=18
            ),
        )
    )

    record = await rig.run(rig.postcall(GeminiTranscriber(client)), call_id, pcm=pcm)

    generate.assert_awaited_once()
    # The verdict on nothing said is the hand-off's to give.
    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == ""
    assert record.hand_off is None
    assert await locks.postcall_pending(rig.redis) == [call_id]


def _transcribed(words: str, reason: str) -> float:
    return TRANSCRIBED_CALLS.labels(words=words, reason=reason)._value.get()


async def test_a_call_with_no_word_from_the_person_is_counted_apart(rig: Rig):
    silent, marks = recording_of(quiet(2.0))
    call_id = await rig.call(silent, marks, end_reason="idle")
    none_before = _transcribed("none", "idle")
    some_before = _transcribed("some", "idle")

    await rig.run(rig.postcall(ScriptedTranscriber(SAID[:1])), call_id, pcm=silent)

    assert _transcribed("none", "idle") == none_before + 1
    assert _transcribed("some", "idle") == some_before


async def test_a_call_that_had_words_then_went_quiet_is_counted_with_words(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, end_reason="idle")
    none_before = _transcribed("none", "idle")
    some_before = _transcribed("some", "idle")

    await rig.run(rig.postcall(ScriptedTranscriber(SAID[:1])), call_id, pcm=pcm)

    assert _transcribed("some", "idle") == some_before + 1
    assert _transcribed("none", "idle") == none_before


async def test_a_call_where_nothing_was_heard_stores_an_empty_transcript(rig: Rig):
    silent, marks = recording_of(quiet(2.0))
    call_id = await rig.call(silent, marks)
    transcriber = ScriptedTranscriber(SAID[:1])

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=silent)

    assert transcriber.calls == []
    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == ""


async def test_a_job_that_fails_is_left_for_another_attempt_then_records_the_failure(
    rig: Rig, mocker: MockerFixture
):
    mocker.patch.object(postcall, "RETRY_BACKOFF_S", 0.0)
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    down = ConnectionError("transcription is down")
    job = rig.postcall(ScriptedTranscriber([down] * 6), attempts=2)

    first = await rig.run(job, call_id, pcm=pcm)

    assert first.status == locks.TRANSCRIBING
    assert await locks.postcall_pending(rig.redis) == [call_id]
    # The claim is given up, so the next sweep tries again.
    assert await rig.redis.get(locks.postcall_claim_key(call_id)) is None
    # The last upload stays for the next attempt.
    assert first.audio_path in rig.recordings.objects

    second = await rig.run(job, call_id, pcm=pcm)

    assert second.status == locks.FAILED
    assert second.hand_off is not None
    assert second.hand_off.error_code == postcall.TRANSCRIPTION_UNAVAILABLE
    assert await locks.postcall_pending(rig.redis) == []
    # Nothing reads the recording again, so it goes.
    assert rig.recordings.objects == {}


async def test_a_turn_whose_transcription_fails_once_is_tried_again(
    rig: Rig, mocker: MockerFixture
):
    mocker.patch.object(postcall, "RETRY_BACKOFF_S", 0.0)
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    transcriber = ScriptedTranscriber([TimeoutError(), SAID[0]])

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert len(transcriber.calls) == 2
    assert record.transcript_of_record == SAID[0]


async def test_a_call_whose_hand_off_answered_is_only_cleared(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    await locks.write_call_record(
        rig.redis,
        call_id,
        {
            "status": locks.HANDED_OFF,
            "hand_off": {"status": "transcribed", "input_mode": "typed"},
        },
    )
    transcriber = ScriptedTranscriber(SAID[:1])

    await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert transcriber.calls == []
    assert await locks.postcall_pending(rig.redis) == []
    assert rig.recordings.objects == {}


# ---------- the sweep ----------


async def test_a_crashed_call_is_transcribed_once_by_one_of_two_pods(rig: Rig):
    """A pod died mid-call: its call never ended, and its recording was last
    uploaded at a checkpoint."""
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks, status="live", end_reason=None)
    await locks.register_live_call(rig.redis, call_id, time.time() - 600)
    transcriber = ScriptedTranscriber(SAID)
    pods = [
        rig.postcall(transcriber, pod="pod-a"),
        rig.postcall(transcriber, pod="pod-b"),
    ]

    started = await asyncio.gather(*(pod.sweep() for pod in pods))
    await asyncio.gather(*(job for pod in pods for job in pod.jobs.values()))

    assert sorted(len(calls) for calls in started) == [0, 1]
    assert len(transcriber.calls) == 2
    record = await locks.read_call(rig.redis, call_id)
    assert record is not None
    assert record.status == locks.TRANSCRIBED
    assert record.end_reason == postcall.CRASHED
    assert record.transcript_of_record == "\n".join(SAID)
    assert record.transcribed_from_upload
    assert rig.recordings.objects == {}
    # Its hand-off is the REST API's.
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_the_sweep_leaves_a_call_whose_transcript_is_made(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    await locks.store_transcript(
        rig.redis, call_id, SAID[0], uid=USER, from_upload=False
    )

    assert await rig.postcall(ScriptedTranscriber()).sweep() == []
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_a_live_call_is_left_to_the_pod_running_it(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, status="live", end_reason=None)
    await locks.register_live_call(rig.redis, call_id, time.time())

    assert await rig.postcall(ScriptedTranscriber()).sweep() == []
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_the_sweep_leaves_a_call_that_may_still_run_to_its_pod(rig: Rig):
    """Out of the live count, as a moment's Redis trouble can leave a call,
    but started too recently to have ended."""
    pcm, marks = recording_of(answer())
    call_id = await rig.call(
        pcm, marks, status="live", end_reason=None, started=time.time()
    )

    assert await rig.postcall(ScriptedTranscriber()).sweep() == []
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_a_job_another_pod_holds_is_taken_up_once_its_claim_lapses(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    await locks.claim_postcall(rig.redis, call_id, "pod-that-died")
    job = rig.postcall(ScriptedTranscriber(SAID[:1]))

    assert await job.sweep() == []

    await rig.redis.delete(locks.postcall_claim_key(call_id))
    assert await job.sweep() == [call_id]
    await asyncio.gather(*job.jobs.values())
    record = await locks.read_call(rig.redis, call_id)
    assert record is not None and record.status == locks.TRANSCRIBED


async def test_a_pending_call_whose_record_expired_is_dropped(rig: Rig):
    await locks.add_postcall_pending(rig.redis, "f" * 32)
    job = rig.postcall(ScriptedTranscriber())

    assert await job.sweep() == ["f" * 32]
    await asyncio.gather(*job.jobs.values())

    assert await locks.postcall_pending(rig.redis) == []


async def test_a_draining_process_takes_no_other_pods_jobs(rig: Rig):
    pcm, marks = recording_of(answer())
    await rig.call(pcm, marks)
    job = rig.postcall(ScriptedTranscriber())
    job.stopped = True

    assert await job.sweep() == []


async def test_the_sweep_takes_only_as_many_jobs_as_fit(rig: Rig):
    pcm, marks = recording_of(answer())
    calls = [await rig.call(pcm, marks) for _ in range(3)]
    go_on = asyncio.Event()

    class Held:
        async def __call__(
            self, wav: bytes, *, first_name: str | None, language: str | None = None
        ):
            await go_on.wait()
            return Transcription(text=SAID[0])

    job = rig.postcall(Held(), max_jobs=2)

    first = await job.sweep()

    assert len(first) == 2
    assert await job.sweep() == []
    go_on.set()
    await asyncio.gather(*job.jobs.values())
    assert await job.sweep() == [call for call in calls if call not in first]
    await asyncio.gather(*job.jobs.values())
    for call_id in calls:
        record = await locks.read_call(rig.redis, call_id)
        assert record is not None and record.status == locks.TRANSCRIBED


# ---------- one job, once in effect ----------


def test_a_claim_outlives_the_longest_call_and_its_job():
    timing = Timing()
    longest_call = (
        CAPS.max_call_s
        + timing.vendor_connect_timeout_s
        + timing.wrap_grace_s
        + timing.finish_grace_s
    )
    assert POSTCALL_CLAIM_TTL_S > longest_call + POSTCALL_JOB_TIMEOUT_S


def test_a_turn_is_given_a_few_times_its_length_to_transcribe():
    assert transcribe_timeout_s(2.0) == pytest.approx(14.0)
    assert transcribe_timeout_s(30.0) == pytest.approx(70.0)


async def test_a_stalled_transcription_is_given_up_after_its_turns_share(
    rig: Rig, mocker: MockerFixture
):
    mocker.patch.object(postcall, "RETRY_BACKOFF_S", 0.0)
    mocker.patch.object(postcall, "transcribe_timeout_s", lambda audio_s: 0.05)

    class Stalled:
        calls = 0

        async def __call__(
            self, wav: bytes, *, first_name: str | None, language: str | None = None
        ):
            Stalled.calls += 1
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)

    record = await rig.run(rig.postcall(Stalled()), call_id, pcm=pcm)

    assert Stalled.calls == 3
    assert record.status == locks.TRANSCRIBING
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_a_job_whose_claim_lapsed_under_it_writes_nothing(rig: Rig):
    """The claim lapses while the first job transcribes, and another pod's
    sweep takes the call up and finishes it. The first job then stops: the
    call's transcript is the second job's."""
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    transcribing = asyncio.Event()
    go_on = asyncio.Event()

    class Held:
        async def __call__(
            self, wav: bytes, *, first_name: str | None, language: str | None = None
        ):
            transcribing.set()
            await go_on.wait()
            return Transcription(text="Words the first job heard.")

    first = rig.postcall(Held(), pod="pod-a")
    assert await locks.claim_postcall(rig.redis, call_id, "pod-a")
    running = asyncio.create_task(first.run(call_id, pcm=pcm))
    await asyncio.wait_for(transcribing.wait(), timeout=5)

    await rig.redis.delete(locks.postcall_claim_key(call_id))
    second = rig.postcall(ScriptedTranscriber(SAID[:1]), pod="pod-b")
    assert await second.sweep() == [call_id]
    await asyncio.gather(*second.jobs.values())
    go_on.set()
    await asyncio.wait_for(running, timeout=5)

    record = await locks.read_call(rig.redis, call_id)
    assert record is not None
    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == SAID[0]
    assert await locks.postcall_pending(rig.redis) == [call_id]


async def test_a_job_that_cannot_reach_redis_still_deletes_its_spool(
    rig: Rig, tmp_path
):
    call_id = tokens.new_call_id()
    recording = CallRecording(
        call_id=call_id,
        user_id=USER,
        spool_dir=tmp_path,
        store=rig.recordings,
        call_store=locks.CallStore(rig.redis, call_id=call_id, user_id=USER),
    )
    recording.append(tone(0.2))
    assert recording.spool.exists()

    async def down():
        raise ConnectionError("redis is down")

    job = PostCall(
        redis=down,
        recordings=rig.recordings,
        transcriber=ScriptedTranscriber(),
        first_name=AsyncMock(return_value=None),
        live_model=LIVE,
        pod="pod-a",
    )
    await job.run(call_id, recording=recording, pcm=tone(0.2))

    assert not recording.spool.exists()


async def test_a_record_that_names_no_owner_is_never_transcribed(rig: Rig):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks)
    await rig.redis.hdel(locks.call_record_key(call_id), "uid")
    transcriber = ScriptedTranscriber(SAID[:1])

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert transcriber.calls == []
    assert record.transcript_of_record is None
    assert await locks.postcall_pending(rig.redis) == []
    assert rig.recordings.objects == {}


# ---------- the recording ----------


async def test_the_whole_recording_is_transcribed_again_over_one_from_an_upload(
    rig: Rig,
):
    """The sweep made the transcript from an upload that stopped short; the
    pod that ran the call holds all of it."""
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks)
    await locks.store_transcript(
        rig.redis, call_id, SAID[0], uid=USER, from_upload=True
    )

    record = await rig.run(rig.postcall(ScriptedTranscriber(SAID)), call_id, pcm=pcm)

    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == "\n".join(SAID)
    assert not record.transcribed_from_upload


async def test_a_transcript_whose_hand_off_answered_is_kept_over_the_recording(
    rig: Rig,
):
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks)
    await locks.store_transcript(
        rig.redis, call_id, SAID[0], uid=USER, from_upload=True
    )
    await locks.write_call_record(
        rig.redis,
        call_id,
        {
            "status": locks.HANDED_OFF,
            "hand_off": {"status": "transcribed", "input_mode": "typed"},
        },
    )
    transcriber = ScriptedTranscriber(SAID)

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert transcriber.calls == []
    assert record.transcript_of_record == SAID[0]
    assert record.status == locks.HANDED_OFF


async def test_a_job_for_a_call_already_transcribed_still_deletes_its_recording(
    rig: Rig, tmp_path
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, uploaded=False)
    await locks.store_transcript(
        rig.redis, call_id, SAID[0], uid=USER, from_upload=False
    )
    recording = CallRecording(
        call_id=call_id,
        user_id=USER,
        spool_dir=tmp_path,
        store=rig.recordings,
        call_store=locks.CallStore(rig.redis, call_id=call_id, user_id=USER),
    )
    recording.append(pcm)
    assert await recording.checkpoint()
    assert rig.recordings.objects

    await rig.run(rig.postcall(ScriptedTranscriber()), call_id, recording=recording)

    assert rig.recordings.objects == {}
    assert not recording.spool.exists()


def _outcomes(outcome: str) -> float:
    return POSTCALLS.labels(outcome=outcome)._value.get()


async def test_a_caught_span_is_silent_in_the_transcribed_clip_while_an_answer_in_the_same_clip_survives(
    rig: Rig,
):
    """The call caught Otto's voice coming back after the person's answer, in
    the same turn of theirs: the transcription hears the answer and not the
    echo."""
    said, echo = tone(0.6), tone(0.6)
    pcm = quiet(0.4) + said + quiet(0.8) + echo + quiet(0.8)
    echo_starts = (len(quiet(0.4) + said + quiet(0.8))) // 2
    span = (echo_starts, echo_starts + len(echo) // 2)
    call_id = await rig.call(pcm, [0, len(pcm) // 2], echo_spans=[span])
    transcriber = ScriptedTranscriber(["I run a bakery."])

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=pcm)

    assert record.transcript_of_record == "I run a bakery."
    [clip] = [pcm_of(wav) for wav in transcriber.wavs]
    # One stretch of speech, the answer's: the echo is silence.
    assert len(vad.segments(clip)) == 1
    unsilenced = ScriptedTranscriber(["I run a bakery."])
    plain = await rig.call(pcm, [0, len(pcm) // 2])
    await rig.run(rig.postcall(unsilenced), plain, pcm=pcm)
    assert len(vad.segments(pcm_of(unsilenced.wavs[0]))) == 2


async def test_a_call_whose_recording_was_lost_says_so(rig: Rig):
    """The relay took the person's audio, and no recording of it is left: no
    verdict on their words, so another call or typing takes them."""
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, uploaded=False)
    transcriber = ScriptedTranscriber(SAID[:1])
    before = _outcomes(postcall.RECORDING_UNAVAILABLE)

    record = await rig.run(rig.postcall(transcriber), call_id, pcm=b"")

    assert record.status == locks.FAILED
    assert record.hand_off is not None
    assert record.hand_off.error_code == postcall.RECORDING_UNAVAILABLE
    assert record.hand_off.input_mode == BrainDumpInputMode.voice
    assert record.transcript_of_record is None
    assert transcriber.calls == []
    assert _outcomes(postcall.RECORDING_UNAVAILABLE) == before + 1
    assert await locks.postcall_pending(rig.redis) == []


async def test_a_crashed_call_with_no_upload_left_says_its_recording_was_lost(
    rig: Rig,
):
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, status="live", end_reason=None, uploaded=False)
    job = rig.postcall(ScriptedTranscriber())

    assert await job.sweep() == [call_id]
    await asyncio.gather(*job.jobs.values())

    record = await locks.read_call(rig.redis, call_id)
    assert record is not None and record.hand_off is not None
    assert record.hand_off.error_code == postcall.RECORDING_UNAVAILABLE


async def test_a_call_that_took_none_of_the_persons_audio_has_an_empty_transcript(
    rig: Rig,
):
    pcm, marks = recording_of()
    call_id = await rig.call(pcm, marks, uploaded=False)

    record = await rig.run(rig.postcall(ScriptedTranscriber()), call_id, pcm=b"")

    assert record.status == locks.TRANSCRIBED
    assert record.transcript_of_record == ""


# ---------- the call's take ----------


async def test_a_calls_take_is_set_from_its_transcript_of_record(rig: Rig):
    settle = AsyncMock()
    pcm, marks = recording_of(answer(), answer())
    started = time.time() - 600
    call_id = await rig.call(
        pcm, marks, started=started, connect_s=1.5, first_task="Bake bread"
    )

    await rig.run(
        rig.postcall(ScriptedTranscriber(SAID), settle_take=settle),
        call_id,
        pcm=pcm,
    )

    settle.assert_awaited_once_with(
        USER,
        call_id,
        started_at=datetime.fromtimestamp(started + 1.5, UTC),
        counts=answer_counts(record_turns("\n".join(SAID))),
        first_task_agreed=True,
        end_reason="otto",
    )


async def test_a_crashed_calls_take_is_cut_off_with_no_first_task(rig: Rig):
    settle = AsyncMock()
    pcm, marks = recording_of(answer(), answer())
    call_id = await rig.call(pcm, marks, status="live", end_reason=None, connect_s=2)

    await rig.run(rig.postcall(ScriptedTranscriber(SAID), settle_take=settle), call_id)

    assert settle.await_args.kwargs["end_reason"] == "cut_off"
    assert settle.await_args.kwargs["first_task_agreed"] is False
    assert settle.await_args.kwargs["counts"].answers == len(SAID)


async def test_a_call_that_never_went_live_sets_no_take(rig: Rig):
    settle = AsyncMock()
    pcm, marks = recording_of(answer())
    call_id = await rig.call(pcm, marks, end_reason="room_error")

    await rig.run(
        rig.postcall(ScriptedTranscriber(SAID), settle_take=settle), call_id, pcm=pcm
    )

    settle.assert_not_awaited()

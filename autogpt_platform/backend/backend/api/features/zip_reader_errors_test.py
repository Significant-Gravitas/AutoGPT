"""Corrupt archives are refused by every zip reader.

Each builder edits a valid archive's headers so that stdlib ``zipfile`` raises
something other than ``BadZipFile`` while opening the archive or reading a
member. The readers must turn each one into their own refusal.
"""

import io
import struct
import zipfile
import zlib
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest

from backend.api.features.skill_zip import package_from_zip
from backend.copilot.tools.skills import SkillPackageError
from backend.util.file_content_parser import check_xlsx_unpacked_size
from backend.util.zip_member import ZipMemberError, check_unpacked_size, iter_member

_LOCAL_HEADER = b"PK\x03\x04"
_CENTRAL_HEADER = b"PK\x01\x02"
_END_RECORD = b"PK\x05\x06"
_SKILL_MD = b"---\nname: example\ndescription: An example skill.\n---\nBody.\n" * 8


def _archive(*members: tuple[str, bytes], method: int) -> bytearray:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        for name, content in members:
            archive.writestr(name, content)
    return bytearray(buffer.getvalue())


def _u16(data: bytearray, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def _u32(data: bytearray, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _put16(data: bytearray, offset: int, value: int) -> None:
    struct.pack_into("<H", data, offset, value)


def _put32(data: bytearray, offset: int, value: int) -> None:
    struct.pack_into("<I", data, offset, value)


def _set_flags(data: bytearray, bits: int) -> bytearray:
    """Set general-purpose flag bits on the first member, in both headers."""
    local, central = data.find(_LOCAL_HEADER), data.find(_CENTRAL_HEADER)
    _put16(data, local + 6, _u16(data, local + 6) | bits)
    _put16(data, central + 8, _u16(data, central + 8) | bits)
    return data


def _corrupt_deflate() -> bytes:
    """The deflate stream starts with bytes that aren't a valid block."""
    data = _archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED)
    local = data.find(_LOCAL_HEADER)
    start = local + 30 + _u16(data, local + 26) + _u16(data, local + 28)
    data[start : start + 6] = b"\xff" * 6
    return bytes(data)


def _patched_data() -> bytes:
    """Flag bit 5 marks compressed patched data, which zipfile can't read."""
    data = _archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED)
    return bytes(_set_flags(data, 0x20))


def _member_past_end() -> bytes:
    """SKILL.md claims more stored bytes than the archive holds. The next
    entry's local header offset lies past the end, so zipfile's overlap bound
    for SKILL.md does too, and the read runs out of file."""
    data = _archive(("SKILL.md", _SKILL_MD), ("b.txt", b"b"), method=zipfile.ZIP_STORED)
    first = data.find(_CENTRAL_HEADER)
    second = data.find(_CENTRAL_HEADER, first + 4)
    _put32(data, first + 20, 4096)  # compressed size
    _put32(data, first + 24, 4096)  # uncompressed size
    _put32(data, second + 42, 0xFF000000)  # local header offset
    return bytes(data)


def _negative_header_offset() -> bytes:
    """The end record places the central directory further in than it is, so
    zipfile shifts every local header offset below zero."""
    data = _archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED)
    end = data.rfind(_END_RECORD)
    _put32(data, end + 16, _u32(data, end + 16) + 1_000_000)
    return bytes(data)


def _non_utf8_name() -> bytes:
    """The UTF-8 flag is set on a member name that isn't UTF-8."""
    data = _archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED)
    local, central = data.find(_LOCAL_HEADER), data.find(_CENTRAL_HEADER)
    data[local + 30] = data[central + 46] = 0xFF
    return bytes(_set_flags(data, 0x800))


def _unsupported_version() -> bytes:
    """The central directory asks for zip version 24.5 to extract."""
    data = _archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED)
    _put16(data, data.find(_CENTRAL_HEADER) + 6, 245)
    return bytes(data)


_READ_FAILURES = [
    pytest.param(_corrupt_deflate, zlib.error, id="corrupt-deflate"),
    pytest.param(_patched_data, NotImplementedError, id="patched-data"),
    pytest.param(_member_past_end, EOFError, id="member-past-end"),
    pytest.param(_negative_header_offset, ValueError, id="negative-header-offset"),
]
# check_members_disjoint reads these refusals out of the central directory,
# before a member is opened, so they carry no stdlib cause.
_STRUCTURALLY_REFUSED = {_member_past_end}
_OPEN_FAILURES = [
    pytest.param(_non_utf8_name, UnicodeDecodeError, id="non-utf8-name"),
    pytest.param(_unsupported_version, NotImplementedError, id="unsupported-version"),
]


@pytest.mark.parametrize(("build", "raised"), _READ_FAILURES)
def test_zipfile_raises_while_reading(
    build: Callable[[], bytes], raised: type[Exception]
):
    """The builders really make stdlib zipfile raise these on a read."""
    with zipfile.ZipFile(io.BytesIO(build())) as archive:
        with pytest.raises(raised):
            archive.read(archive.infolist()[0])


@pytest.mark.parametrize(("build", "raised"), _OPEN_FAILURES)
def test_zipfile_raises_while_opening(
    build: Callable[[], bytes], raised: type[Exception]
):
    with pytest.raises(raised):
        zipfile.ZipFile(io.BytesIO(build()))


@pytest.mark.parametrize(("build", "raised"), _READ_FAILURES)
def test_iter_member_refuses_unreadable_member(
    build: Callable[[], bytes], raised: type[Exception]
):
    with zipfile.ZipFile(io.BytesIO(build())) as archive:
        with pytest.raises(ZipMemberError) as refused:
            list(iter_member(archive, archive.infolist()[0], max_bytes=1 << 20))
    assert isinstance(refused.value.__cause__, raised)


@pytest.mark.parametrize("reader", ["unpacked_size", "skill_package", "xlsx"])
@pytest.mark.parametrize(("build", "raised"), _READ_FAILURES + _OPEN_FAILURES)
def test_corrupt_archive_is_refused(
    build: Callable[[], bytes], raised: type[Exception], reader: str
):
    data = build()
    refusal: Exception
    if reader == "skill_package":
        with pytest.raises(SkillPackageError) as refused_package:
            package_from_zip(data)
        assert not refused_package.value.over_limit
        refusal = refused_package.value.__cause__
        assert isinstance(refusal, ZipMemberError)
    else:
        with pytest.raises(ZipMemberError) as refused_member:
            if reader == "xlsx":
                check_xlsx_unpacked_size(io.BytesIO(data), source="file_content_parser")
            else:
                check_unpacked_size(
                    io.BytesIO(data), max_member_bytes=1 << 20, max_total_bytes=1 << 22
                )
        refusal = refused_member.value
    if build in _STRUCTURALLY_REFUSED:
        assert refusal.__cause__ is None
        assert "entries overlap" in str(refusal)
    else:
        assert isinstance(refusal.__cause__, raised)


def test_the_central_directory_check_wins_over_the_read_refusal(monkeypatch):
    """_member_past_end is both structurally inconsistent and unreadable, so it
    reaches check_members_disjoint and the read path. The structural refusal is
    the one a caller gets, and no member is opened to produce it."""
    data = _member_past_end()  # writestr opens members, so build before the spy
    opened = MagicMock(side_effect=AssertionError("a member was read"))
    monkeypatch.setattr(zipfile.ZipFile, "open", opened)

    with pytest.raises(ZipMemberError, match="entries overlap"):
        check_unpacked_size(
            io.BytesIO(data), max_member_bytes=1 << 20, max_total_bytes=1 << 22
        )
    opened.assert_not_called()


def test_memory_error_while_reading_is_not_turned_into_a_refusal():
    data = bytes(_archive(("SKILL.md", _SKILL_MD), method=zipfile.ZIP_DEFLATED))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        with patch.object(zipfile.ZipExtFile, "read", side_effect=MemoryError):
            with pytest.raises(MemoryError):
                list(iter_member(archive, archive.infolist()[0], max_bytes=1 << 20))

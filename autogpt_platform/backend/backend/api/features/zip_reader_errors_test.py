import io
import zipfile
import zlib
from unittest.mock import patch

import pytest

from backend.api.features.skill_zip import package_from_zip
from backend.copilot.tools.skills import SkillPackageError
from backend.util.file_content_parser import check_xlsx_unpacked_size
from backend.util.zip_member import ZipMemberError, check_unpacked_size, iter_member


@pytest.fixture
def archive_bytes() -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("SKILL.md", b"example")
    return data.getvalue()


@pytest.fixture(
    params=[
        (zipfile.ZipExtFile, "read", zlib.error("invalid block type")),
        (zipfile.ZipFile, "open", NotImplementedError("compressed patched data")),
        (zipfile.ZipExtFile, "read", EOFError()),
        (zipfile.ZipFile, "open", ValueError("negative seek value")),
    ],
    ids=["deflate", "patched-data", "truncated-member", "header-offset"],
)
def member_failure(request):
    return request.param


def test_iter_member_translates_reader_failure(archive_bytes, member_failure):
    owner, method, error = member_failure
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        info = archive.getinfo("SKILL.md")
        with patch.object(owner, method, side_effect=error):
            with pytest.raises(ZipMemberError) as refused:
                list(iter_member(archive, info, max_bytes=100))
    assert refused.value.__cause__ is error


@pytest.mark.parametrize("reader", ["unpacked_size", "skill_package", "xlsx"])
def test_member_failure_refuses_archive(archive_bytes, member_failure, reader):
    owner, method, error = member_failure
    with patch.object(owner, method, side_effect=error):
        _assert_refusal(reader, archive_bytes, error)


@pytest.mark.parametrize("reader", ["unpacked_size", "skill_package", "xlsx"])
@pytest.mark.parametrize(
    "error",
    [
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        NotImplementedError("zip file version"),
    ],
    ids=["member-name", "archive-version"],
)
def test_open_failure_refuses_archive(archive_bytes, error, reader):
    with patch.object(zipfile.ZipFile, "__init__", side_effect=error):
        _assert_refusal(reader, archive_bytes, error)


def _assert_refusal(reader, data, error):
    if reader == "skill_package":
        with pytest.raises(SkillPackageError) as refused:
            package_from_zip(data)
        assert not refused.value.over_limit
        cause = refused.value.__cause__
        assert isinstance(cause, ZipMemberError)
        assert cause.__cause__ is error
    else:
        with pytest.raises(ZipMemberError) as refused:
            if reader == "xlsx":
                check_xlsx_unpacked_size(io.BytesIO(data), source="file_content_parser")
            else:
                check_unpacked_size(
                    io.BytesIO(data), max_member_bytes=100, max_total_bytes=100
                )
        assert refused.value.__cause__ is error

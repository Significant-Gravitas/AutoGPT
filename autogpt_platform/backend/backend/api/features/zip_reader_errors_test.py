"""Corrupt archives are refused by skill uploads and spreadsheet readers."""

import io
from collections.abc import Callable

import pytest

from backend.api.features.skill_zip import package_from_zip
from backend.copilot.tools.skills import SkillPackageError
from backend.util.file_content_parser import check_xlsx_unpacked_size
from backend.util.zip_member import ZipMemberError

from backend.util.zip_member_errors_test import _OPEN_FAILURES, _READ_FAILURES


@pytest.mark.parametrize("reader", ["skill_package", "xlsx"])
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
        assert "zip the folder again and upload it" in str(refused_package.value)
        if raised is EOFError:
            assert "the archive ends early" in str(refused_package.value)
        refusal = refused_package.value.__cause__
        assert isinstance(refusal, ZipMemberError)
    else:
        with pytest.raises(ZipMemberError) as refused_member:
            check_xlsx_unpacked_size(io.BytesIO(data), source="file_content_parser")
        assert "zip the folder" not in str(refused_member.value)
        refusal = refused_member.value
    assert isinstance(refusal.__cause__, raised)

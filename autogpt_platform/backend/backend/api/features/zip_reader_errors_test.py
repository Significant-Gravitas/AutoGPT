"""Corrupt archives are refused by skill uploads and spreadsheet readers."""

import io
import zipfile
from collections.abc import Callable

import pytest

from backend.api.features.skill_zip import package_from_zip
from backend.copilot.tools.skills import SkillPackageError
from backend.util.file_content_parser import check_xlsx_unpacked_size
from backend.util.zip_member import ZipMemberError
from backend.util.zip_member_errors_test import (
    _OPEN_FAILURES,
    _READ_FAILURES,
    _STRUCTURALLY_REFUSED,
)


@pytest.mark.parametrize("reader", ["skill_package", "xlsx"])
@pytest.mark.parametrize(("build", "raised"), _READ_FAILURES + _OPEN_FAILURES)
def test_corrupt_archive_is_refused(
    build: Callable[[], bytes], raised: type[Exception], reader: str
):
    data = build()
    refusal: Exception
    public_message: str
    if reader == "skill_package":
        with pytest.raises(SkillPackageError) as refused_package:
            package_from_zip(data)
        assert not refused_package.value.over_limit
        assert "zip the folder again and upload it" in str(refused_package.value)
        public_message = str(refused_package.value)
        refusal = refused_package.value.__cause__
        assert isinstance(refusal, ZipMemberError)
    else:
        with pytest.raises(ZipMemberError) as refused_member:
            check_xlsx_unpacked_size(io.BytesIO(data), source="file_content_parser")
        refusal = refused_member.value
        public_message = str(refusal)
        assert "zip the folder" not in public_message
    if build in _STRUCTURALLY_REFUSED:
        assert refusal.__cause__ is None
        assert "entries overlap" in public_message
        return
    assert isinstance(refusal.__cause__, raised)

    library_message = str(refusal.__cause__)
    if library_message:
        assert library_message not in str(refusal)
        assert library_message not in public_message


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_xlsx_unsupported_compression_omits_deflate_hint(method: int):
    workbook = io.BytesIO()
    with zipfile.ZipFile(workbook, "w", compression=method) as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")

    with pytest.raises(
        ZipMemberError, match="unsupported compression method"
    ) as refused:
        check_xlsx_unpacked_size(workbook, source="file_content_parser")

    assert "deflate" not in str(refused.value).lower()

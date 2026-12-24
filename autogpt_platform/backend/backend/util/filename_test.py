import random
import unicodedata

import pytest

from backend.util.filename import (
    MAX_FILENAME_BYTES,
    MAX_FILENAME_LENGTH,
    sanitize_filename,
)


class TestSanitizeFilenameByteLimit:
    """Filesystems cap a name component at 255 bytes, not characters (#15651)."""

    @staticmethod
    def _assert_fits(result: str) -> None:
        encoded = result.encode("utf-8")
        assert len(encoded) <= MAX_FILENAME_BYTES < 255
        # Round-trips, i.e. no code point was split at the cut.
        assert encoded.decode("utf-8") == result

    @pytest.mark.parametrize(
        "filename",
        [
            "夜" * 84 + ".txt",  # 88 chars / 256 bytes: under the old char cap
            "夜" * 300 + ".txt",
            "🌙" * 64 + ".png",  # 4-byte code points
            "Nachtschicht " + "🌙" * 190 + ".png",
            "a" + "夜" * 100 + ".txt",  # cut lands mid-character without care
            "ab" + "🌙" * 80 + ".md",
        ],
        ids=[
            "cjk-256-bytes",
            "cjk-long",
            "emoji",
            "mixed-emoji",
            "cjk-odd-boundary",
            "emoji-odd-boundary",
        ],
    )
    def test_multibyte_names_fit_and_keep_extension(self, filename: str):
        result = sanitize_filename(filename)

        self._assert_fits(result)
        assert result.endswith(filename.rsplit(".", 1)[1])
        assert result.rsplit(".", 1)[1] == filename.rsplit(".", 1)[1]
        assert filename.startswith(result.rsplit(".", 1)[0])

    def test_long_ascii_name_keeps_extension(self):
        result = sanitize_filename("a" * 300 + ".pdf")

        self._assert_fits(result)
        assert result.endswith(".pdf")
        assert len(result) == 200  # the character cap still applies

    def test_long_multibyte_name_without_extension(self):
        result = sanitize_filename("夜" * 300)

        self._assert_fits(result)
        assert result == "夜" * 80

    def test_long_text_after_dot_is_not_treated_as_extension(self):
        result = sanitize_filename("report." + "夜" * 300)

        self._assert_fits(result)
        assert result.startswith("report.")

    @pytest.mark.parametrize(
        "filename",
        ["夜" * 20 + ".txt", "🌙 moon.png", "a.b"],
        ids=["cjk", "emoji", "ascii"],
    )
    def test_short_names_are_unchanged(self, filename: str):
        assert sanitize_filename(filename) == filename


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("a\x00b.txt", "a_b.txt"),
        ("a\x0fb\x7f.txt", "a_b_.txt"),
        ("\udc80.txt", "_.txt"),
        ("ok\ud800name.md", "ok_name.md"),
        ("a\x80b\x9f.txt", "a_b_.txt"),
    ],
)
def test_unsafe_code_points_are_replaced(filename: str, expected: str):
    assert sanitize_filename(filename) == expected


def test_generated_filenames_are_safe():
    rng = random.Random(42)
    ranges = [
        (0, 31),
        (0x7F, 0x9F),
        (0xD800, 0xDFFF),
        (0, 0x10FFFF),
    ]
    for _ in range(300):
        alphabet = list("a./\\夜🌙") + [chr(rng.randint(lo, hi)) for lo, hi in ranges]
        filename = "".join(
            rng.choices(alphabet, k=rng.randint(0, 2 * MAX_FILENAME_LENGTH))
        )
        result = sanitize_filename(filename)

        assert result not in {"", ".", ".."}
        assert "/" not in result and "\\" not in result
        assert all(unicodedata.category(char) != "Cc" for char in result)
        assert len(result) <= MAX_FILENAME_LENGTH
        assert len(result.encode("utf-8")) <= MAX_FILENAME_BYTES

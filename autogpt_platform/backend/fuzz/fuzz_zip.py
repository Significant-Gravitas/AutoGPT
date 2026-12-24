"""The capped zip readers in backend.util.zip_member, which unpack skill
packages, spreadsheets and previews.

Properties, for any archive:
- open_zip, iter_member and check_unpacked_size raise only ZipMemberError,
  the error the platform's entry points turn away a bad archive with;
- no member yields more bytes than its cap;
- ZipMemberTooLarge names the cap it hit, and a count past it.

Input: byte 0 sets the member cap, 1 + 64 * byte 0, and the archive cap is
four times that; the rest is the archive.
"""

import io

from fuzz.harness import fuzz, target_imports

with target_imports(__name__, "backend.util.zip_member", "zipfile"):
    from backend.util.zip_member import (
        ZipMemberError,
        ZipMemberTooLarge,
        check_unpacked_size,
        iter_member,
        open_zip,
    )

# Members read one by one; check_unpacked_size reads them all.
MAX_MEMBERS = 64


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    member_cap = 1 + data[0] * 64
    archive = data[1:]
    try:
        with open_zip(io.BytesIO(archive)) as zip_file:
            for info in zip_file.infolist()[:MAX_MEMBERS]:
                produced = 0
                try:
                    for chunk in iter_member(zip_file, info, max_bytes=member_cap):
                        produced += len(chunk)
                except ZipMemberTooLarge as refusal:
                    _check_refusal(refusal, {"member": member_cap})
                except ZipMemberError:
                    pass
                if produced > member_cap:
                    raise AssertionError(f"A member yielded {produced} > {member_cap}")
    except ZipMemberError:
        pass
    try:
        check_unpacked_size(
            io.BytesIO(archive),
            max_member_bytes=member_cap,
            max_total_bytes=4 * member_cap,
        )
    except ZipMemberTooLarge as refusal:
        _check_refusal(refusal, {"member": member_cap, "archive": 4 * member_cap})
    except ZipMemberError:
        pass


def _check_refusal(refusal: ZipMemberTooLarge, caps: dict[str, int]) -> None:
    if caps.get(refusal.cap) != refusal.limit or refusal.counted <= refusal.limit:
        raise AssertionError(
            f"Refused past the {refusal.cap} cap of {refusal.limit} at "
            f"{refusal.counted} bytes; the caps were {caps}"
        )


if __name__ == "__main__":
    fuzz(test_one_input)

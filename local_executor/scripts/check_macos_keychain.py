"""What macOS asks a person about AutoGPT's keychain items, checked on a Mac
with nobody at it.

    python scripts/check_macos_keychain.py

macOS asks before a program reads a keychain item another program wrote,
and the Mac build has no lasting identity, so each version of it is another
program. Nobody can answer that dialog on a CI runner, so this turns the
dialog off for the process that reads (`SecKeychainSetUserInteractionAllowed`):
a read that would have asked then fails where it stands, and the check
counts those. It runs the package's own code against the login keychain,
with the keyring package's real macOS backend, and has "another version"
write its items by a small program of its own (macos_keychain_probe.c).

What it holds:

- a Mac that never had AutoGPT is asked nothing, and a version is never
  asked about what it wrote itself;
- every item is named AutoGPT, which is what the dialog quotes;
- a start with no sign-in reads no key, whatever an earlier install left;
- carrying over an earlier version's audit key, and its sign-in, asks once
  each, of the earlier item, and of nothing else;
- a version stores over a sign-in the one before it wrote, which macOS
  refuses it outright and with no dialog, and takes an earlier one away;
- a sign-out fails, and says so, where an earlier version's sign-in could
  not be taken away, and the item is still there.

What it can't hold, and only a person at a Mac can: what the dialog looks
like, and that Always Allow is remembered for the version that was allowed.

It keeps to items of its own: a sign-in for an address that is nobody's
(`keychain-check.invalid`) and an audit key under an account of its own. It
never reads, writes or deletes an item a real install would have, and takes
its own away when it ends. It still refuses to run outside GitHub Actions
unless it is told `--on-this-mac`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
# The check's own names in the keychain: none is a real install's.
ADDRESS = "https://keychain-check.invalid"
AUDIT_ACCOUNT = "audit_key.keychain-check"
# How long one step may take. One that waits for a dialog never returns.
SECONDS = 60
# What macOS answers a read it would have asked a person about, with the
# dialog turned off, and a delete of another program's item.
WOULD_ASK, ANOTHERS = -25293, -25244

# Run in a process of its own for each step: the package's code, with the
# dialog off and every keychain call noted. It prints one JSON object.
STEP = r"""
import asyncio, ctypes, ctypes.util, json, subprocess, sys
from pathlib import Path

security = ctypes.CDLL(ctypes.util.find_library("Security"))
assert security.SecKeychainSetUserInteractionAllowed(False) == 0

import keyring, keyring.errors
from autogpt_local_executor import audit, auth, cli, keychain
from autogpt_local_executor.auth import KeychainTokenStore
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import NoSignInError

step, folder, address, account = sys.argv[1:5]
audit.KEYCHAIN_AUDIT_KEY_USERNAME = account
config = ShimConfig(platform_url=address, allowed_root=Path(folder), audit_log_path=Path(folder, "audit.log"))
store = KeychainTokenStore(config)
calls, ran = [], []
get, put, delete = keyring.get_password, keyring.set_password, keyring.delete_password
tool = keychain._run_security

def status(exc):
    return getattr(exc.__cause__, "args", (None,))[0]

def noted(what, call):
    def made(service, name, *value):
        try:
            got = call(service, name, *value)
        except keyring.errors.KeyringError as exc:
            calls.append([what, service, name, status(exc)])
            raise
        calls.append([what, service, name, "none" if what == "read" and got is None else "ok"])
        return got
    return made

def noted_tool(arguments):
    done = tool(arguments)
    ran.append([arguments, done.returncode])
    return done

keyring.get_password = noted("read", get)
keyring.set_password = noted("write", put)
keyring.delete_password = noted("delete", delete)
keychain._run_security = noted_tool

said = None
try:
    if step == "names":
        said = [store._record_key, store._record("access", "refresh")]
    elif step == "first start":
        said = [store.look_for_a_start(), audit.get_or_create_audit_key(config.audit_log_path).hex() != ""]
    elif step == "sign in":
        asyncio.run(store.store_tokens("access", "refresh"))
    elif step == "its own":
        said = [store.look_for_a_start(), asyncio.run(store.get_access_token()),
                len(audit.get_or_create_audit_key(config.audit_log_path))]
    elif step == "start with no sign-in":
        try:
            cli._end_where_no_sign_in_is_kept(store)
        except NoSignInError:
            said = "no sign-in"
    elif step == "audit key":
        said = len(audit.get_or_create_audit_key(config.audit_log_path))
    elif step == "sign-in":
        said = store.signed_in()
    elif step == "store over":
        keychain.write(keyring, keychain.SERVICE, store._record_key, store._record("new", "new"))
        said = asyncio.run(store.get_access_token())
    elif step == "sign out, the tool fails":
        def fails(arguments):
            ran.append([arguments, 1])
            return subprocess.CompletedProcess(arguments, 1)
        keychain._run_security = fails
        asyncio.run(store.clear_tokens())
    elif step == "take away":
        said = keychain.forget(keyring, keychain.EARLIER_SERVICE, store._record_key)
    else:
        raise SystemExit(f"no such step: {step}")
    failed = None
except Exception as exc:
    failed = [type(exc).__name__, status(exc)]
print(json.dumps({"calls": calls, "ran": ran, "said": said, "failed": failed}))
"""


class Wrong(Exception):
    """The check found something other than it holds."""


def held(holds: bool, what: str) -> None:
    print(f"  {'ok  ' if holds else 'WRONG'} {what}", flush=True)
    if not holds:
        raise Wrong(what)


def run(argv: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=SECONDS, stdin=subprocess.DEVNULL, env=env
    )


class Check:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.probe = str(folder / "macos_keychain_probe")
        self.env = {
            **os.environ,
            "PYTHONPATH": str(PACKAGE_ROOT),
            # The lock files of the sign-in's turn and of the audit key.
            "AUTOGPT_SHIM_FALLBACK_DIR": str(folder / "own"),
        }
        self.record, self.pair = "", ""

    def step(self, name: str) -> dict:
        """Run one step of the package's code as this Python, the "new
        version", with the dialog off."""
        done = run(
            [sys.executable, "-c", STEP, name, str(self.folder), ADDRESS, AUDIT_ACCOUNT],
            env=self.env,
        )
        if done.returncode != 0 or not done.stdout.strip():
            raise Wrong(f"the step {name!r} did not run: {done.stderr[-2000:]}")
        answer = json.loads(done.stdout.strip().splitlines()[-1])
        for call in answer["calls"]:
            print(f"    {call[0]:6} {call[1]} / {call[2][:24]} -> {call[3]}")
        for arguments, code in answer["ran"]:
            print(f"    macOS's own tool: security {' '.join(arguments)[:70]} -> {code}")
        return answer

    def another_version_wrote(self, service: str, account: str, value: str) -> None:
        done = run([self.probe, service, account, value])
        held(done.returncode == 0, f"another program wrote {service} / {account[:24]}")

    def names(self) -> list[tuple[str, str]]:
        from autogpt_local_executor.keychain import EARLIER_SERVICE, SERVICE

        # Never an empty account: the tool would take it for any account.
        return [
            (service, account)
            for service in (SERVICE, EARLIER_SERVICE)
            for account in (self.record, AUDIT_ACCOUNT)
            if account
        ]

    def there(self, service: str, account: str) -> bool:
        """Whether the keychain holds the item, by its attributes alone
        (`find-generic-password` without `-w` or `-g` reads no secret)."""
        return (
            run(["security", "find-generic-password", "-s", service, "-a", account]).returncode == 0
        )

    def clean(self) -> None:
        for service, account in self.names():
            run(["security", "delete-generic-password", "-s", service, "-a", account])
        (self.folder / "audit.log").unlink(missing_ok=True)

    def run(self) -> None:
        from autogpt_local_executor.keychain import EARLIER_SERVICE, SERVICE

        built = run(
            [
                "cc",
                str(HERE / "macos_keychain_probe.c"),
                *("-framework", "Security", "-framework", "CoreFoundation"),
                *("-o", self.probe),
            ]
        )
        held(built.returncode == 0, f"the other program is built {built.stderr[-300:]}")
        self.record, self.pair = self.step("names")["said"]
        self.clean()
        asks = [WOULD_ASK]

        print("\nA Mac that never had AutoGPT, at its first start", flush=True)
        first = self.step("first start")
        held(
            first["failed"] is None and first["said"] == [False, True], "no sign-in, and a key made"
        )
        held(
            all(call[3] in ("none", "ok") for call in first["calls"]),
            "nothing it read or wrote would have asked",
        )

        print("\nWhat this version wrote itself", flush=True)
        self.step("sign in")
        own = self.step("its own")
        held(own["failed"] is None and own["said"] == [True, "access", 32], "read back")
        held(all(call[3] == "ok" for call in own["calls"]), "no read of its own items would ask")
        held(
            {call[1] for call in own["calls"]} == {SERVICE},
            f"every item is named {SERVICE}, which is what the dialog quotes",
        )
        for service, account in self.names():
            held(
                self.there(service, account) == (service == SERVICE), f"{service} / {account[:24]}"
            )
        self.clean()

        print("\nA start with no sign-in, where an earlier install left its audit key", flush=True)
        self.another_version_wrote(EARLIER_SERVICE, AUDIT_ACCOUNT, "ab" * 32)
        start = self.step("start with no sign-in")
        held(start["said"] == "no sign-in" and start["failed"] is None, "it ends as not signed in")
        held(
            {call[2] for call in start["calls"]} == {self.record},
            "it read the sign-in's items and never the audit key",
        )
        held(all(call[3] == "none" for call in start["calls"]), "nothing it read would have asked")

        print("\nThe earlier version's audit key, at the start after a sign-in", flush=True)
        key = self.step("audit key")
        would_ask = [call for call in key["calls"] if call[3] in asks]
        held(
            would_ask == [["read", EARLIER_SERVICE, AUDIT_ACCOUNT, WOULD_ASK]],
            "one read would ask a person, and it is the earlier item's",
        )
        held(
            key["calls"][0] == ["read", SERVICE, AUDIT_ACCOUNT, "none"],
            f"the read under {SERVICE} comes first and asks nothing",
        )

        print("\nThe earlier version's sign-in, at its first read", flush=True)
        self.another_version_wrote(EARLIER_SERVICE, self.record, self.pair)
        sign_in = self.step("sign-in")
        would_ask = [call for call in sign_in["calls"] if call[3] in asks]
        held(
            would_ask == [["read", EARLIER_SERVICE, self.record, WOULD_ASK]],
            "one read would ask a person, and it is the earlier item's",
        )

        print("\nA sign-in the version before this one stored, written over", flush=True)
        self.another_version_wrote(SERVICE, self.record, self.pair)
        over = self.step("store over")
        held(over["failed"] is None, f"stored {over['failed'] or ''}")
        held(
            over["calls"][0] == ["write", SERVICE, self.record, ANOTHERS],
            "macOS refuses the keyring package's own write, as another program's item",
        )
        held(
            over["ran"] == [[["delete-generic-password", "-s", SERVICE, "-a", self.record], 0]],
            "macOS's own tool deleted it, given the two names and no more",
        )
        held(over["said"] == "new", "and what was stored is read back, unasked")

        print("\nA sign-out, where macOS's own tool fails", flush=True)
        out = self.step("sign out, the tool fails")
        held(out["failed"] == ["PasswordDeleteError", None], f"it fails ({out['failed']})")
        held(
            out["calls"]
            == [
                ["delete", SERVICE, self.record, "ok"],
                ["delete", EARLIER_SERVICE, self.record, ANOTHERS],
            ],
            "it deleted its own item, and macOS refused it the earlier version's",
        )
        held(
            not self.there(SERVICE, self.record) and self.there(EARLIER_SERVICE, self.record),
            "the earlier sign-in is still there, as the sign-out said",
        )

        print("\nAn earlier version's sign-in, taken away", flush=True)
        taken = self.step("take away")
        held(taken["said"] is True, "the delete says the item is gone")
        held(not self.there(EARLIER_SERVICE, self.record), "and it is")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--on-this-mac",
        action="store_true",
        help="run outside GitHub Actions, in the login keychain of whoever runs it",
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        print("This check is for macOS.")
        return 2
    if os.environ.get("GITHUB_ACTIONS") != "true" and not args.on_this_mac:
        print(
            "Not on GitHub Actions. This check adds items of its own to the login keychain "
            "of whoever runs it, and deletes them again; say --on-this-mac to run it here."
        )
        return 2
    sys.path.insert(0, str(PACKAGE_ROOT))
    with tempfile.TemporaryDirectory() as folder:
        check = Check(Path(folder))
        try:
            check.run()
        except Wrong as wrong:
            print(f"\nThe check failed: {wrong}")
            return 1
        finally:
            check.clean()
    print("\nThe keychain asks what the check holds it to.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

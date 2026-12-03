"""HTTPS for the fakes: AutoPilot reaches an MCP server only over https, so a
journeys stack also serves the scripted model on a port with TLS.

``make_certificates`` makes a throwaway certificate authority and a server
certificate it signs for the names the platform reaches the fake by, with the
system's ``openssl`` (Python's standard library can't make a certificate), and
writes the authority's certificate where OpenSSL's hashed-directory lookup
finds it: ``<ca dir>/<subject hash>.0``. A service that adds that directory to
``SSL_CERT_DIR`` trusts the fake, and nothing else it didn't trust before.
The authority's key is gone once the server certificate is signed, and each
start makes a new authority under a new name, removing the one before.

It removes only what it wrote, which ``MARKER`` heads. A directory holding
anything else, such as the system's authorities, is refused unchanged.
"""

import ipaddress
import secrets
import ssl
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

# Longer than any journeys run; nothing is kept between starts.
VALID_DAYS = "7"
# P-256 keys, which are quick to make.
NEW_KEY = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-noenc")
CA_EXTENSIONS = (
    "basicConstraints=critical,CA:TRUE",
    "keyUsage=critical,keyCertSign,cRLSign",
)
SERVER_EXTENSIONS = (
    "basicConstraints=critical,CA:FALSE",
    "keyUsage=critical,digitalSignature",
    "extendedKeyUsage=serverAuth",
)
# How long the fake waits for a client to finish its handshake.
HANDSHAKE_TIMEOUT_S = 10.0
# The first line of each authority's file; OpenSSL skips text before a
# certificate.
MARKER = b"# A throwaway authority from scripted_model, which removes it.\n"


def make_certificates(ca_dir: Path, names: Sequence[str]) -> ssl.SSLContext:
    """A server context with a certificate for ``names``, its authority's
    certificate written to ``ca_dir`` in place of one an earlier start wrote.
    Refuses a ``ca_dir`` holding anything else, and leaves it as it was."""
    if not names:
        raise ValueError("name the hosts the certificate is for")
    ca_dir.mkdir(parents=True, exist_ok=True)
    earlier = _earlier_authorities(ca_dir)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        ca_cert, ca_key = work / "ca.pem", work / "ca.key"
        cert, key = work / "server.pem", work / "server.key"
        _certify(
            ca_cert,
            ca_key,
            f"/CN=scripted-model journeys CA {secrets.token_hex(4)}",
            CA_EXTENSIONS,
        )
        _certify(
            cert,
            key,
            f"/CN={names[0]}",
            (f"subjectAltName={_alt_names(names)}", *SERVER_EXTENSIONS),
            signer=("-CA", ca_cert, "-CAkey", ca_key),
        )
        subject_hash = _openssl("x509", "-noout", "-subject_hash", "-in", ca_cert)
        for older in earlier:
            older.unlink()
        authority = ca_dir / f"{subject_hash.strip()}.0"
        authority.write_bytes(MARKER + ca_cert.read_bytes())
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
    return context


def _earlier_authorities(ca_dir: Path) -> list[Path]:
    """The authorities earlier starts wrote to ``ca_dir``. Raises if it holds
    anything else, as a directory this module doesn't own would."""
    entries = sorted(ca_dir.iterdir())
    others = [entry.name for entry in entries if not _wrote(entry)]
    if others:
        raise RuntimeError(
            f"{ca_dir} holds files scripted_model didn't write "
            f"({', '.join(others[:3])}{', ...' if len(others) > 3 else ''}); "
            "give SCRIPTED_MODEL_TLS_CA_DIR a directory of its own"
        )
    return entries


def _wrote(entry: Path) -> bool:
    if entry.is_symlink() or not entry.is_file():
        return False
    with entry.open("rb") as file:
        return file.read(len(MARKER)) == MARKER


def _certify(
    cert: Path,
    key: Path,
    subject: str,
    extensions: Sequence[str],
    signer: Sequence[str | Path] = (),
) -> None:
    """A new key in ``key`` and its certificate in ``cert``: self-signed, or
    signed by ``signer`` (``-CA <certificate> -CAkey <key>``)."""
    args: list[str | Path] = ["req", "-x509", "-new", *NEW_KEY]
    args += ["-keyout", key, "-out", cert, "-days", VALID_DAYS, "-subj", subject]
    args += signer
    for extension in extensions:
        args += ["-addext", extension]
    _openssl(*args)


def _alt_names(names: Sequence[str]) -> str:
    entries = []
    for name in names:
        try:
            ipaddress.ip_address(name)
        except ValueError:
            entries.append(f"DNS:{name}")
        else:
            entries.append(f"IP:{name}")
    return ",".join(entries)


def _openssl(*args: str | Path) -> str:
    done = subprocess.run(
        ["openssl", *(str(arg) for arg in args)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"openssl {args[0]} failed: {done.stderr.strip()}")
    return done.stdout

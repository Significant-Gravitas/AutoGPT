import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

MANIFEST = "ci-overlay-base.json"
OIDS = "base-database-oids.json"


def plan(event_name: str, event: dict, ref: str, sha: str) -> dict[str, str]:
    producer = event_name in {"push", "workflow_dispatch"} and ref == "refs/heads/dev"
    base = ""
    if event_name == "pull_request" and event["pull_request"]["base"]["ref"] == "dev":
        base = event["pull_request"]["base"]["sha"]
    elif (
        event_name == "merge_group"
        and event["merge_group"]["base_ref"] == "refs/heads/dev"
    ):
        base = event["merge_group"]["base_sha"]
    if (base and not re.fullmatch(r"[0-9a-f]{40}", base)) or (
        producer and not re.fullmatch(r"[0-9a-f]{40}", sha)
    ):
        raise ValueError("CodeQL cache requires a complete commit ID")
    return {
        "producer": str(producer).lower(),
        "consumer": str(bool(base)).lower(),
        "commit": sha if producer else base,
    }


def oid_digest(database: Path) -> str:
    raw = (database / OIDS).read_bytes()
    oids = json.loads(raw)
    if not isinstance(oids, dict) or not oids:
        raise ValueError("CodeQL base has no source inventory")
    for path, oid in oids.items():
        if (
            not isinstance(path, str)
            or not path
            or path.startswith("/")
            or ".." in path.split("/")
            or not isinstance(oid, str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", oid)
        ):
            raise ValueError("Invalid CodeQL source inventory")
    return hashlib.sha256(raw).hexdigest()


def is_overlay_base(database: Path, codeql: str) -> bool:
    result = subprocess.check_output(
        [codeql, "resolve", "database", str(database / "python"), "--format=json"],
        text=True,
        timeout=30,
    )
    return "overlayBaseSpecifier" in json.loads(result)


def valid(database: Path, key: str, codeql: str) -> bool:
    try:
        expected = {"key": key, "oids_sha256": oid_digest(database)}
        return json.loads(
            (database / MANIFEST).read_text(encoding="utf-8")
        ) == expected and is_overlay_base(database, codeql)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return False


def record(database: Path, key: str, codeql: str) -> None:
    digest = oid_digest(database)
    if not is_overlay_base(database, codeql):
        raise ValueError("CodeQL did not produce a reusable base database")
    (database / MANIFEST).write_text(
        json.dumps({"key": key, "oids_sha256": digest}), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["plan", "select", "record"])
    parser.add_argument("--database", type=Path)
    parser.add_argument("--key")
    parser.add_argument("--codeql")
    args = parser.parse_args()
    if args.command == "record":
        record(args.database, args.key, args.codeql)
        return
    if args.command == "plan":
        event = json.loads(
            Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
        )
        outputs = plan(
            os.environ["GITHUB_EVENT_NAME"],
            event,
            os.environ["GITHUB_REF"],
            os.environ["GITHUB_SHA"],
        )
        digest = hashlib.sha256()
        root = Path(__file__).resolve().parents[2]
        for name in (".github/workflows/codeql.yml", ".github/scripts/codeql_cache.py"):
            digest.update((root / name).read_bytes())
        runtime = f"{os.environ['RUNNER_OS']}-{os.environ['RUNNER_ARCH']}"
        outputs["prefix"] = f"ci-codeql-dev-v1-{runtime}-{digest.hexdigest()}-"
    else:
        outputs = {
            "mode": "overlay" if valid(args.database, args.key, args.codeql) else "none"
        }
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        for key, value in outputs.items():
            stream.write(f"{key}={value}\n")
    print(json.dumps(outputs, sort_keys=True))


if __name__ == "__main__":
    main()

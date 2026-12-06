import argparse
import json
from pathlib import Path

from codeql_cache import MANIFEST, OIDS, record, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--codeql", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record(args.database, args.key, args.codeql)
    if not valid(args.database, args.key, args.codeql):
        raise RuntimeError("Real overlay-base database was not accepted")
    if valid(args.database, "changed-key", args.codeql):
        raise RuntimeError("Wrong analysis configuration was accepted")
    if valid(args.database / "missing", args.key, args.codeql):
        raise RuntimeError("Missing database was accepted")
    originals = {name: (args.database / name).read_bytes() for name in (MANIFEST, OIDS)}
    for name in originals:
        path = args.database / name
        try:
            path.unlink()
            if valid(args.database, args.key, args.codeql):
                raise RuntimeError(f"Missing {name} was accepted")
            path.write_text("malformed", encoding="utf-8")
            if valid(args.database, args.key, args.codeql):
                raise RuntimeError(f"Malformed {name} was accepted")
        finally:
            path.write_bytes(originals[name])
    if not valid(args.database, args.key, args.codeql):
        raise RuntimeError("Probe failed to restore the real database metadata")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "valid_accepted": True,
        "wrong_key_rejected": True,
        "missing_database_rejected": True,
        "missing_metadata_rejected": True,
        "malformed_metadata_rejected": True,
    }
    (args.output / "cache-validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

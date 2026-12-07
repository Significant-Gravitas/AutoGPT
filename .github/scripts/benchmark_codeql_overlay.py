import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

PROBE_NAME = "codeql_overlay_probe.py"
PROBE = """import subprocess
from flask import Flask, request

app = Flask(__name__)

@app.route("/codeql-overlay-probe")
def command_probe():
    return subprocess.check_output(request.args["command"], shell=True).decode()
"""


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def git_oids(source: Path) -> dict[str, str]:
    result = subprocess.check_output(
        ["git", "ls-files", "-s", "-z"], cwd=source
    ).decode()
    entries = {}
    for entry in result.split("\0"):
        if not entry:
            continue
        metadata, path = entry.split("\t", 1)
        _, oid, stage = metadata.split()
        if stage != "0":
            raise RuntimeError("Cannot compare an unmerged index")
        entries[path] = oid
    return entries


def summarize_sarif(path: Path) -> dict:
    sarif = json.loads(path.read_text())
    rules, results = [], []
    probe_found = False
    for run in sarif["runs"]:
        tool = run["tool"]
        components = [tool["driver"], *tool.get("extensions", [])]
        run_rules = {
            rule["id"]
            for component in components
            for rule in component.get("rules", [])
        }
        if not run_rules:
            raise RuntimeError("CodeQL report contains no query rules")
        rules.extend(run_rules)
        for invocation in run.get("invocations", []):
            if invocation.get("executionSuccessful") is False:
                raise RuntimeError("CodeQL analysis did not complete")
        for result in run.get("results", []):
            if result["ruleId"] not in run_rules:
                raise RuntimeError("CodeQL finding is missing its query rule")
            locations = []
            for location in result.get("locations", []):
                physical = location.get("physicalLocation", {})
                artifact = physical.get("artifactLocation", {})
                uri = artifact.get("uri")
                if uri is None and "index" in artifact:
                    uri = run["artifacts"][artifact["index"]]["location"]["uri"]
                locations.append({"uri": uri, "region": physical.get("region")})
                if (
                    uri
                    and uri.endswith(PROBE_NAME)
                    and result["ruleId"] == "py/command-line-injection"
                ):
                    probe_found = True
            results.append(
                {
                    "rule": result["ruleId"],
                    "message": result["message"],
                    "locations": locations,
                }
            )
    return {
        "rules_count": len(set(rules)),
        "rules_sha256": fingerprint(sorted(set(rules))),
        "findings_count": len(results),
        "findings_sha256": fingerprint(sorted(results, key=lambda r: json.dumps(r))),
        "probe_found": probe_found,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codeql", required=True)
    parser.add_argument("--mode", choices=["base", "full", "overlay"], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": args.mode,
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.source, text=True
        ).strip(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "steps": [],
    }
    if args.mode != "base":
        (args.source / PROBE_NAME).write_text(PROBE)
        subprocess.run(["git", "add", PROBE_NAME], cwd=args.source, check=True)
    oids = git_oids(args.source)
    config = args.output / "config.yml"
    config.write_text(
        "paths-ignore:\n  - classic/frontend/build/**\n"
        "  - autogpt_platform/catalog/provenance/originals/**\n"
    )
    init = [
        "database",
        "init",
        str(args.database),
        "--db-cluster",
        "--language=python",
        "--build-mode=none",
        f"--source-root={args.source}",
        f"--codescanning-config={config}",
        "--no-calculate-baseline",
    ]
    if args.mode == "base":
        init.append("--overlay-base")
    elif args.mode == "overlay":
        old = json.loads((args.database / "file-oids.json").read_text())
        changes = sorted(
            p for p in oids.keys() | old.keys() if oids.get(p) != old.get(p)
        )
        if PROBE_NAME not in changes:
            raise RuntimeError("Positive control must appear in the overlay changes")
        changed_path = args.output / "overlay-changes.json"
        changed_path.write_text(json.dumps({"changes": changes}))
        init.append(f"--overlay-changes={changed_path}")
        report["changed_files"] = len(changes)
    commands = [
        init,
        [
            "database",
            "trace-command",
            str(args.database),
            "--db-cluster",
            "--index-traceless-dbs",
            "--threads=4",
            "--ram=14000",
        ],
        [
            "database",
            "finalize",
            str(args.database / "python"),
            "--threads=4",
            "--ram=14000",
        ],
        [
            "database",
            "analyze",
            str(args.database / "python"),
            "codeql/python-queries:codeql-suites/python-code-scanning.qls",
            "--format=sarifv2.1.0",
            f"--output={args.output / 'results.sarif'}",
            "--threads=4",
            "--ram=14000",
        ],
    ]
    try:
        for command in commands:
            started = time.perf_counter()
            subprocess.run([args.codeql, *command], cwd=args.source, check=True)
            report["steps"].append(
                {"command": command[1], "seconds": time.perf_counter() - started}
            )
        report.update(summarize_sarif(args.output / "results.sarif"))
        if args.mode != "base" and not report["probe_found"]:
            raise RuntimeError(
                "CodeQL did not detect the injected command-injection probe"
            )
        if args.mode == "base":
            (args.database / "file-oids.json").write_text(json.dumps(oids))
            subprocess.run(
                [
                    args.codeql,
                    "database",
                    "cleanup",
                    str(args.database / "python"),
                    "--cache-cleanup=overlay",
                ],
                check=True,
            )
        report["success"] = True
    finally:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

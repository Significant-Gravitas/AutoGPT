import argparse
import json
import subprocess
from pathlib import Path

from benchmark_codeql_overlay import PROBE, PROBE_NAME, summarize_sarif

REMOVED = "codeql_overlay_removed.py"
ROUTE = "codeql_overlay_route.py"
POLICY = "codeql_overlay_policy.py"
ROUTE_SOURCE = """import subprocess
from flask import Flask, request
from codeql_overlay_policy import command

app = Flask(__name__)

@app.route("/codeql-overlay-cross-file")
def cross_file_probe():
    return subprocess.check_output(command(request.args["command"]), shell=True).decode()
"""


def prepare(source: Path, mode: str) -> None:
    files = {
        ROUTE: ROUTE_SOURCE,
        POLICY: "def command(value):\n    return "
        + ('"echo safe"' if mode == "base" else "value")
        + "\n",
        REMOVED if mode == "base" else PROBE_NAME: PROBE,
    }
    for name, content in files.items():
        (source / name).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", *files], cwd=source, check=True)


def summarize(source: Path, sarif: Path, output: Path, mode: str) -> None:
    summary = summarize_sarif(sarif)
    affected = set()
    data = json.loads(sarif.read_text(encoding="utf-8"))
    for run in data["runs"]:
        for finding in run.get("results", []):
            if finding["ruleId"] != "py/command-line-injection":
                continue
            for location in finding.get("locations", []):
                artifact = location["physicalLocation"]["artifactLocation"]
                if "uri" not in artifact:
                    artifact = run["artifacts"][artifact["index"]]["location"]
                affected.add(artifact["uri"].rsplit("/", 1)[-1])
    expected = {REMOVED} if mode == "base" else {PROBE_NAME, ROUTE}
    actual = affected & {REMOVED, PROBE_NAME, ROUTE}
    summary.update(
        mode=mode,
        source_sha=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True
        ).strip(),
        probes=sorted(actual),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if actual != expected:
        raise RuntimeError(f"Positive controls changed: {actual} != {expected}")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "summarize", "compare"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--mode", choices=["base", "full", "overlay"])
    parser.add_argument("--sarif", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.mode)
    elif args.command == "summarize":
        summarize(args.source, args.sarif, args.output, args.mode)
    else:
        full = json.loads(args.baseline.read_text(encoding="utf-8"))
        overlay = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
        for key in (
            "source_sha",
            "rules_count",
            "rules_sha256",
            "findings_count",
            "findings_sha256",
            "probes",
        ):
            if full[key] != overlay[key]:
                raise RuntimeError(f"Native action results differ: {key}")
        print("Native action rules, findings and all positive controls match")


if __name__ == "__main__":
    main()

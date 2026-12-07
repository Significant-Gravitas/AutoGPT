import argparse
import copy
import json
from pathlib import Path


def split_report(document: dict) -> tuple[dict, dict]:
    if document.get("SchemaVersion") != 2:
        raise ValueError("Expected Trivy schema version 2")
    if document.get("ArtifactType") != "container_image":
        raise ValueError("Expected a container image scan")
    results = document.get("Results")
    if not isinstance(results, list) or not results:
        raise ValueError("The combined scan has no package results")
    critical = copy.deepcopy(document)
    secrets = copy.deepcopy(document)
    critical["Results"] = []
    secrets["Results"] = []
    for original in results:
        result = copy.deepcopy(original)
        if not isinstance(result, dict):
            raise ValueError("Invalid scan result")
        kind = result.get("Class")
        if kind == "secret":
            if any(
                result.get(key)
                for key in ("Vulnerabilities", "Misconfigurations", "Licenses")
            ):
                raise ValueError("Unexpected findings in a secret result")
            secrets["Results"].append(result)
        elif kind in {"os-pkgs", "lang-pkgs"}:
            if any(
                result.get(key) for key in ("Secrets", "Misconfigurations", "Licenses")
            ):
                raise ValueError("Unexpected findings in a package result")
            secret_packages = copy.deepcopy(result)
            secret_packages.pop("Vulnerabilities", None)
            secrets["Results"].append(secret_packages)
            if "Vulnerabilities" in result:
                findings = result["Vulnerabilities"]
                if not isinstance(findings, list):
                    raise ValueError("Invalid vulnerability list")
                if any(
                    not isinstance(item, dict)
                    or item.get("Severity") not in {"HIGH", "CRITICAL"}
                    for item in findings
                ):
                    raise ValueError("Unexpected vulnerability severity")
                result["Vulnerabilities"] = [
                    item for item in findings if item["Severity"] == "CRITICAL"
                ]
            critical["Results"].append(result)
        else:
            raise ValueError(f"Unexpected scan result class: {kind}")
    if not critical["Results"]:
        raise ValueError("The combined scan has no package results")
    return critical, secrets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.source.read_text(encoding="utf-8"))
    critical, secrets = split_report(document)
    for name, report in (
        ("trivy-critical.json", critical),
        ("trivy-secrets.json", secrets),
    ):
        (args.report_dir / name).write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

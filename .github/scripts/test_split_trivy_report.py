import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from split_trivy_report import split_report
from verify_single_container_reports import verify_trivy

IMAGE = "appliance:diagnostic"


def scan_report() -> dict:
    return {
        "SchemaVersion": 2,
        "ArtifactType": "container_image",
        "ArtifactName": IMAGE,
        "Metadata": {"ImageID": "sha256:" + "a" * 64},
        "Results": [{"Target": "image (debian)", "Class": "os-pkgs", "Type": "debian"}],
    }


class SplitTrivyReportTests(unittest.TestCase):
    def test_clean_combined_scan_is_accepted_by_both_existing_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "combined.json"
            source.write_text(json.dumps(scan_report()), encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("split_trivy_report.py")),
                    str(source),
                    "--report-dir",
                    str(root),
                ],
                check=True,
            )
            for name in ("trivy-critical.json", "trivy-secrets.json"):
                verify_trivy(root / name, IMAGE)

    def test_critical_vulnerability_and_high_secret_still_fail_the_existing_gates(self):
        source = scan_report()
        high = {"VulnerabilityID": "high", "Severity": "HIGH", "FixedVersion": "2"}
        critical = {
            "VulnerabilityID": "critical",
            "Severity": "CRITICAL",
            "FixedVersion": "2",
        }
        source["Results"][0]["Vulnerabilities"] = [high, critical]
        secret = {
            "Target": "app/config",
            "Class": "secret",
            "Secrets": [{"RuleID": "probe", "Severity": "HIGH"}],
        }
        source["Results"].append(secret)
        original = copy.deepcopy(source)
        vulnerabilities, secrets = split_report(source)
        self.assertEqual(source, original)
        self.assertEqual(vulnerabilities["Results"][0]["Vulnerabilities"], [critical])
        self.assertEqual(secrets["Results"][-1], secret)
        self.assertNotIn("Vulnerabilities", secrets["Results"][0])
        with tempfile.TemporaryDirectory() as directory:
            for name, report in (
                ("trivy-critical.json", vulnerabilities),
                ("trivy-secrets.json", secrets),
            ):
                path = Path(directory) / name
                path.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "contains findings"):
                    verify_trivy(path, IMAGE)

    def test_only_high_vulnerabilities_remain_outside_the_existing_critical_gate(self):
        source = scan_report()
        source["Results"][0]["Vulnerabilities"] = [
            {"Severity": "HIGH", "FixedVersion": "2"}
        ]
        vulnerabilities, _ = split_report(source)
        self.assertEqual(vulnerabilities["Results"][0]["Vulnerabilities"], [])

    def test_both_reports_retain_the_scanned_package_inventory(self):
        source = scan_report()
        packages = [{"Name": "example", "Version": "1.0", "ID": "example@1.0"}]
        source["Results"][0]["Packages"] = packages
        for report in split_report(source):
            self.assertEqual(report["Results"][0]["Packages"], packages)
            self.assertEqual(report["Metadata"], source["Metadata"])

    def test_incomplete_or_unexpected_scan_cannot_become_clean_reports(self):
        malformed = [
            {**scan_report(), "Results": []},
            {**scan_report(), "Results": None},
            {**scan_report(), "SchemaVersion": 3},
            {**scan_report(), "ArtifactType": "filesystem"},
            {**scan_report(), "Results": [{"Class": "secret"}]},
            {**scan_report(), "Results": [{"Class": "unknown"}]},
        ]
        for changed in (
            {"Vulnerabilities": None},
            {"Vulnerabilities": [{"Severity": "unknown"}]},
            {"Secrets": [{"Severity": "HIGH"}]},
        ):
            report = scan_report()
            report["Results"][0].update(changed)
            malformed.append(report)
        for report in malformed:
            with self.subTest(report=report), self.assertRaises(ValueError):
                split_report(report)


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from benchmark_codeql_overlay import PROBE_NAME, summarize_sarif


class SarifSummaryTests(unittest.TestCase):
    def report(self, *, grouped=True):
        rules = [{"id": "py/command-line-injection"}, {"id": "py/sql-injection"}]
        return {
            "runs": [
                {
                    "tool": {
                        "driver": {"rules": [] if grouped else rules},
                        "extensions": [{"rules": rules}] if grouped else [],
                    },
                    "invocations": [{"executionSuccessful": True}],
                    "artifacts": [{"location": {"uri": PROBE_NAME}}],
                    "results": [
                        {
                            "ruleId": "py/command-line-injection",
                            "message": {"text": "Untrusted command"},
                            "locations": [
                                {
                                    "physicalLocation": {
                                        "artifactLocation": {"index": 0},
                                        "region": {"startLine": 8},
                                    }
                                }
                            ],
                        }
                    ],
                }
            ]
        }

    def summarize(self, report):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.sarif"
            path.write_text(json.dumps(report), encoding="utf-8")
            return summarize_sarif(path)

    def test_extension_and_driver_rules_produce_the_same_inventory(self):
        grouped = self.summarize(self.report())
        self.assertEqual(grouped, self.summarize(self.report(grouped=False)))
        self.assertEqual(grouped["rules_count"], 2)
        self.assertEqual(grouped["findings_count"], 1)
        self.assertTrue(grouped["probe_found"])

    def test_empty_rule_inventory_is_rejected(self):
        report = self.report()
        report["runs"][0]["tool"]["extensions"] = []
        with self.assertRaisesRegex(RuntimeError, "no query rules"):
            self.summarize(report)

    def test_finding_without_a_matching_rule_is_rejected(self):
        report = self.report()
        report["runs"][0]["results"][0]["ruleId"] = "py/unknown"
        with self.assertRaisesRegex(RuntimeError, "missing its query rule"):
            self.summarize(report)

    def test_failed_analysis_is_rejected(self):
        report = self.report()
        report["runs"][0]["invocations"][0]["executionSuccessful"] = False
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            self.summarize(report)


if __name__ == "__main__":
    unittest.main()

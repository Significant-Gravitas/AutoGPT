import copy
import unittest

from benchmark_next16_cache import application_routes


class NextRouteInventoryTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "app-paths": ["/_not-found/page", "/api/auth/route", "/home/page"],
            "pages": ["/_app", "/_document", "/_error"],
        }
        self.candidate = {
            "app-paths": [
                "/_global-error/page",
                "/_not-found/page",
                "/api/auth/route",
                "/home/page",
            ],
            "pages": ["/500"],
        }

    def test_expected_framework_routes_preserve_application_inventory(self):
        original = copy.deepcopy(self.candidate)
        self.assertEqual(
            application_routes(self.baseline, "baseline"),
            application_routes(self.candidate, "candidate"),
        )
        self.assertEqual(self.candidate, original)

    def test_missing_application_route_remains_a_mismatch(self):
        self.candidate["app-paths"].remove("/api/auth/route")
        self.assertNotEqual(
            application_routes(self.baseline, "baseline"),
            application_routes(self.candidate, "candidate"),
        )

    def test_extra_application_route_remains_a_mismatch(self):
        self.candidate["app-paths"].append("/extra/page")
        self.assertNotEqual(
            application_routes(self.baseline, "baseline"),
            application_routes(self.candidate, "candidate"),
        )

    def test_missing_or_unexpected_framework_routes_fail(self):
        cases = [
            ("baseline", "pages", ["/_app", "/_document"]),
            ("baseline", "pages", ["/_app", "/_document", "/_error", "/500"]),
            ("candidate", "pages", []),
            ("candidate", "pages", ["/500", "/unexpected"]),
            ("candidate", "app-paths", self.baseline["app-paths"]),
            ("candidate", "app-paths", ["/_global-error/page", "/home/page"]),
        ]
        for version, key, value in cases:
            with self.subTest(version=version, key=key, value=value):
                report = copy.deepcopy(getattr(self, version))
                report[key] = value
                with self.assertRaises(AssertionError):
                    application_routes(report, version)


if __name__ == "__main__":
    unittest.main()

"""The organization gate decides who sees organizations; it never decides who
pays. Its modules import nothing that decides the paywall or a plan, so
turning organizations on or off for an account can't change what it is
charged or refused for payment. And the REST app installs the gate's request
boundary as it is built."""

import ast
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
GATE_MODULES = [
    "api/features/orgs/rollout.py",
    "api/org_rollout.py",
    "data/org_access.py",
    "data/organization_access.py",
    "api/features/admin/org_access_admin_routes.py",
]
# What decides the paywall or a plan's entitlements, by module name prefix.
PAYMENT_MODULES = (
    "backend.copilot.rate_limit",
    "backend.util.entitlements",
    "backend.data.entitlement",
    "backend.data.org_plan",
)


def _imported(tree: ast.Module) -> set[str]:
    """Every module a file imports, with the names it imports from each."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


@pytest.mark.parametrize("module", GATE_MODULES)
def test_the_gate_imports_nothing_that_decides_payment(module: str):
    tree = ast.parse((BACKEND / module).read_text(encoding="utf-8"))

    payment = sorted(
        name for name in _imported(tree) if name.startswith(PAYMENT_MODULES)
    )

    assert payment == [], f"{module} imports {payment}"


def test_the_rest_app_installs_the_boundary_as_it_is_built():
    """The boundary is an override on the REST app, installed at import right
    after the app is made. Tests that clear the app's overrides take it off
    for the tests after them, so the tests that drive it install it again;
    this checks the app does so itself."""
    tree = ast.parse((BACKEND / "api/rest_api.py").read_text(encoding="utf-8"))
    statements = [ast.unparse(node) for node in tree.body]
    built = next(i for i, s in enumerate(statements) if s.startswith("app = "))

    assert statements[built + 1] == "install_org_rollout_boundary(app)"


def test_the_check_sees_such_an_import():
    tree = ast.parse(
        "from backend.data import entitlement_limits\n"
        "import backend.copilot.rate_limit\n"
        "from backend.data.org_plan_summary import summary\n"
    )

    assert sorted(n for n in _imported(tree) if n.startswith(PAYMENT_MODULES)) == [
        "backend.copilot.rate_limit",
        "backend.data.entitlement_limits",
        "backend.data.org_plan_summary",
        "backend.data.org_plan_summary.summary",
    ]

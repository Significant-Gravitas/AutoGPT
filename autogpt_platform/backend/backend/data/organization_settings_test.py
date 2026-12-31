"""Who manages an organization's own workflows, as its settings read."""

import json
from typing import Any

import pytest

from backend.data.organization_settings import (
    company_workflow_managers,
    with_company_workflow_managers,
)


@pytest.mark.parametrize(
    ("settings", "managers"),
    [
        ({}, "ADMINS"),
        ({"memory": {"holdBuffer": False}}, "ADMINS"),
        ({"companyWorkflows": {"managers": "ADMINS"}}, "ADMINS"),
        ({"companyWorkflows": {"managers": "MEMBERS"}}, "MEMBERS"),
        # Nobody here writes these, and what can't be told from every member is not.
        ({"companyWorkflows": {"managers": "members"}}, "ADMINS"),
        ({"companyWorkflows": {"managers": True}}, "ADMINS"),
        ({"companyWorkflows": {"managers": ["MEMBERS"]}}, "ADMINS"),
        ({"companyWorkflows": "MEMBERS"}, "ADMINS"),
        ({"companyWorkflows": None}, "ADMINS"),
        ([], "ADMINS"),
        (None, "ADMINS"),
    ],
)
def test_only_the_owner_and_admins_unless_it_says_every_member(
    settings: Any, managers: str
) -> None:
    # The column gives a dict, or the text it was made with.
    for kept in (settings, json.dumps(settings)):
        assert company_workflow_managers(kept) == managers
    assert company_workflow_managers("not json") == "ADMINS"


def test_a_change_keeps_the_other_settings() -> None:
    settings = {"memory": {"holdBuffer": False}, "companyWorkflows": {"other": 1}}

    assert with_company_workflow_managers(settings, "MEMBERS") == {
        "memory": {"holdBuffer": False},
        "companyWorkflows": {"other": 1, "managers": "MEMBERS"},
    }

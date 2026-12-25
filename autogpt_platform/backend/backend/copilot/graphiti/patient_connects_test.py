"""Live FalkorDB fixtures share the longer test connect timeout."""

import ast
import inspect
from pathlib import Path

import pytest

from .config import graphiti_config
from .conftest import clean_graph, patient_connects, scope_graph
from .dream_ratification_integration_test import dream_graph


def _fixture_function(fixture: object):
    return (
        getattr(fixture, "__wrapped__", None)
        or getattr(fixture, "_fixture_function", None)
        or fixture
    )


def _fixture_params(fixture: object) -> set[str]:
    return set(inspect.signature(_fixture_function(fixture)).parameters)


def test_live_graph_fixtures_use_the_patient_connect_timeout() -> None:
    assert "falkordb_available" in _fixture_params(patient_connects)
    for fixture in (clean_graph, scope_graph, dream_graph):
        assert "patient_connects" in _fixture_params(fixture)


def test_live_tests_wait_for_falkordb_through_the_patient_fixture() -> None:
    """A test or fixture that asks only whether FalkorDB is there connects with
    production's 1-second limit, which a busy runner can miss."""
    impatient = [
        f"{path.name}:{node.lineno} {node.name}"
        for path in sorted(Path(__file__).parent.glob("*_test.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and "falkordb_available" in {arg.arg for arg in node.args.args}
    ]
    assert not impatient, "take patient_connects instead: " + ", ".join(impatient)


def test_patient_connects_sets_the_timeout_and_restores_it() -> None:
    before = graphiti_config.falkordb_socket_connect_timeout
    with pytest.MonkeyPatch.context() as mp:
        _fixture_function(patient_connects)(True, mp)
        assert graphiti_config.falkordb_socket_connect_timeout == 10.0
    assert graphiti_config.falkordb_socket_connect_timeout == before

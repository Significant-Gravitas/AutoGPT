"""Live FalkorDB fixtures share the longer test connect timeout."""

import inspect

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


def test_patient_connects_sets_the_timeout_and_restores_it() -> None:
    before = graphiti_config.falkordb_socket_connect_timeout
    with pytest.MonkeyPatch.context() as mp:
        _fixture_function(patient_connects)(True, mp)
        assert graphiti_config.falkordb_socket_connect_timeout == 10.0
    assert graphiti_config.falkordb_socket_connect_timeout == before

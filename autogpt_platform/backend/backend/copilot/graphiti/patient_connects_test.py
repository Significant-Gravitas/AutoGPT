"""Live FalkorDB fixtures share the longer test connect timeout."""

import inspect

from .conftest import clean_graph, patient_connects, scope_graph
from .dream_ratification_integration_test import dream_graph


def _fixture_params(fixture: object) -> set[str]:
    fn = (
        getattr(fixture, "__wrapped__", None)
        or getattr(fixture, "_fixture_function", None)
        or fixture
    )
    return set(inspect.signature(fn).parameters)


def test_live_graph_fixtures_use_the_patient_connect_timeout() -> None:
    assert "falkordb_available" in _fixture_params(patient_connects)
    for fixture in (clean_graph, scope_graph, dream_graph):
        assert "patient_connects" in _fixture_params(fixture)

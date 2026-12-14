"""The published OpenAPI document keeps only the schemas something reaches."""

import logging

import pytest
from fastapi import FastAPI

from backend.api.utils.openapi import _drop_unreachable_schemas, sort_openapi


def test_a_schema_nothing_reaches_is_dropped_and_every_reached_one_kept():
    """Reached from a path, through another schema, from another component,
    or by a discriminator's mapping, a schema stays; one a field kept out of
    the schema left behind goes."""
    ref = "#/components/schemas/"
    document = {
        "paths": {"/a": {"get": {"responses": {"200": {"$ref": f"{ref}A"}}}}},
        "components": {
            "responses": {"Err": {"content": {"schema": {"$ref": f"{ref}Err"}}}},
            "schemas": {
                "A": {"properties": {"b": {"$ref": f"{ref}B"}}},
                "B": {"discriminator": {"mapping": {"d": f"{ref}D"}}},
                "D": {"type": "object"},
                "Err": {"type": "object"},
                "Left": {"properties": {"x": {"type": "string"}}},
            },
        },
    }

    _drop_unreachable_schemas(document)

    assert sorted(document["components"]["schemas"]) == ["A", "B", "D", "Err"]


def test_a_schema_only_a_webhook_reaches_is_kept():
    """OpenAPI 3.1 lists webhooks beside the paths, and a webhook's payload is
    as much a part of the published API as a route's answer."""
    ref = "#/components/schemas/"
    payload = {"content": {"application/json": {"schema": {"$ref": f"{ref}Ran"}}}}
    document = {
        "paths": {},
        "webhooks": {"ran": {"post": {"requestBody": payload}}},
        "components": {"schemas": {"Ran": {"type": "object"}, "Left": {}}},
    }

    assert _drop_unreachable_schemas(document) == ["Left"]
    assert list(document["components"]["schemas"]) == ["Ran"]


@pytest.mark.parametrize(
    "drops_expected, level",
    [(False, logging.WARNING), (True, logging.INFO)],
    ids=["an external app", "the main app"],
)
def test_a_left_out_schema_is_a_warning_unless_the_app_means_it(
    caplog: pytest.LogCaptureFixture, drops_expected: bool, level: int
):
    """Only the main app means to leave schemas out of its document. One an
    external app's public document loses is one an outside client loses."""
    app = FastAPI()
    app.openapi = lambda: {"paths": {}, "components": {"schemas": {"Left": {}}}}
    sort_openapi(app, drops_expected=drops_expected)

    with caplog.at_level(logging.INFO, logger="backend.api.utils.openapi"):
        app.openapi()

    [record] = [r for r in caplog.records if "Left out schemas" in r.getMessage()]
    assert record.levelno == level
    assert record.getMessage().endswith(": Left")

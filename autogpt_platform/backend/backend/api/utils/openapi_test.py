"""The published OpenAPI document keeps only the schemas something reaches."""

from backend.api.utils.openapi import _drop_unreachable_schemas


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

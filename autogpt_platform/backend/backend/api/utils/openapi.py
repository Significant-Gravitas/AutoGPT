import logging
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI

logger = logging.getLogger(__name__)

_SCHEMA_REF = "#/components/schemas/"


def sort_openapi(app: FastAPI, *, drops_expected: bool = False) -> None:
    """
    Patch a FastAPI instance's `openapi()` method to sort the endpoints,
    schemas, and responses.

    The schemas it leaves out are logged, at warning level unless
    *drops_expected*: only the main app means to leave any out (state kept
    out of its answers), so one an external app's public document loses is
    one an outside client loses.
    """
    wrapped_openapi = app.openapi
    log = logger.info if drops_expected else logger.warning

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = wrapped_openapi()
        if dropped := _drop_unreachable_schemas(openapi_schema):
            log(f"Left out schemas no route reaches: {', '.join(dropped)}")

        # Sort endpoints
        openapi_schema["paths"] = dict(sorted(openapi_schema["paths"].items()))

        # Sort endpoints -> methods
        for p in openapi_schema["paths"].keys():
            openapi_schema["paths"][p] = dict(
                sorted(openapi_schema["paths"][p].items())
            )

            # Sort endpoints -> methods -> responses
            for m in openapi_schema["paths"][p].keys():
                openapi_schema["paths"][p][m]["responses"] = dict(
                    sorted(openapi_schema["paths"][p][m]["responses"].items())
                )

        # Sort schemas and responses as well
        for k in openapi_schema["components"].keys():
            openapi_schema["components"][k] = dict(
                sorted(openapi_schema["components"][k].items())
            )

        app.openapi_schema = openapi_schema
        return openapi_schema

    app.openapi = custom_openapi


def _drop_unreachable_schemas(openapi_schema: dict[str, Any]) -> list[str]:
    """Drop component schemas no path, webhook or other component reaches,
    directly or through another schema. A field kept out of the schema
    (``SkipJsonSchema``) still leaves its model's definition, which would
    publish state no answer carries, and change the generated client whenever
    that state does.

    So the published document, and the client generated from it, carries a
    model only while some route's request or answer reaches it. A model the
    frontend needs that no route returns has to be put on one: added to
    ``components`` some other way, it is dropped here. Returns the names
    dropped, which tests pin for each app that publishes a document (the main
    app in ``routes_test``, the external ones in ``published_documents_test``),
    so a model that starts being dropped fails there before a client loses
    it."""
    components = openapi_schema.get("components", {})
    schemas = components.get("schemas", {})
    roots = {k: v for k, v in components.items() if k != "schemas"}
    pending = [
        *_schema_refs(openapi_schema.get("paths", {})),
        *_schema_refs(openapi_schema.get("webhooks", {})),
        *_schema_refs(roots),
    ]
    reached: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(_schema_refs(schemas.get(name, {})))
    dropped = sorted(set(schemas) - reached)
    for name in dropped:
        del schemas[name]
    return dropped


def _schema_refs(node: Any) -> Iterator[str]:
    """Every schema *node* names, by ``$ref`` or a discriminator's mapping."""
    if isinstance(node, str):
        if node.startswith(_SCHEMA_REF):
            yield node.removeprefix(_SCHEMA_REF)
    elif isinstance(node, dict):
        for value in node.values():
            yield from _schema_refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _schema_refs(value)

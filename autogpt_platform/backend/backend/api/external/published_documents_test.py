"""The external apps' published documents drop no schema."""

import pytest
import pytest_mock
from fastapi import FastAPI

from backend.api.external.v1.app import v1_app
from backend.api.external.v2.app import v2_app
from backend.api.utils import openapi as openapi_utils


@pytest.mark.parametrize("app", [v1_app, v2_app], ids=["v1", "v2"])
def test_the_external_documents_drop_no_schema(
    app: FastAPI, mocker: pytest_mock.MockerFixture
) -> None:
    """These documents are public, so a model dropped from one is one an
    outside client loses. Each schema they define is reached by a route, so
    one that starts being dropped fails here until a route carries it or this
    test names it."""
    drop = mocker.spy(openapi_utils, "_drop_unreachable_schemas")
    app.openapi_schema = None

    app.openapi()

    assert drop.spy_return == []

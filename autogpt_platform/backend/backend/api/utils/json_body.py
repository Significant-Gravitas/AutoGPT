from fastapi import Response


def json_body_response(body: bytes, injected: Response) -> Response:
    """*body*, a JSON document, as a route's response, with the headers its
    dependencies set on the injected ``Response``: FastAPI adds those itself only
    to a response it builds from a returned value."""
    response = Response(body, media_type="application/json")
    response.headers.raw.extend(injected.headers.raw)
    return response

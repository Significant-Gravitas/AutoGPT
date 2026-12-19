from scripts.org_gate_answers import Answer, Recording, diff


def _answer(route: str, status: int | None, digest: str) -> Answer:
    body = "timeout" if status is None else digest
    return Answer(
        variant="orgs_off", route=route, status=status, digest=digest, body=body
    )


def test_a_route_that_timed_out_in_both_recordings_is_listed_apart():
    before = Recording(
        answers=[
            _answer("GET /same", 200, "a"),
            _answer("GET /changed", 200, "a"),
            _answer("GET /slow", None, ""),
        ]
    )
    after = Recording(
        answers=[
            _answer("GET /same", 200, "a"),
            _answer("GET /changed", 403, "b"),
            _answer("GET /slow", None, ""),
        ]
    )

    report = diff(before, after).splitlines()

    assert report[0] == (
        "### orgs_off: 1 of 3 routes differ; 1 timed out in both, not compared"
    )
    assert [line for line in report if line.startswith("| `")] == [
        "| `GET /changed` | 200 `a` | 403 `b` |"
    ]
    assert report[-1] == "Timed out in both: `GET /slow`"


def test_a_route_that_timed_out_once_differs():
    before = Recording(answers=[_answer("GET /slow", None, "")])
    after = Recording(answers=[_answer("GET /slow", 200, "a")])

    assert diff(before, after).splitlines() == [
        "### orgs_off: 1 of 1 routes differ",
        "| Route | Before | After |",
        "|---|---|---|",
        "| `GET /slow` | None `timeout` | 200 `a` |",
    ]


def test_a_route_compares_across_the_move_to_api_internal():
    before = Recording(answers=[_answer("GET /api/orgs", 200, "a")])
    after = Recording(answers=[_answer("GET /api/internal/orgs", 200, "a")])

    assert diff(before, after).splitlines() == ["### orgs_off: 0 of 1 routes differ"]

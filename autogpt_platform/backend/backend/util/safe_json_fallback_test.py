from prisma import Json

from backend.util.json import SafeJson


class UnserializableScalar:
    __slots__ = ()

    def __str__(self) -> str:
        raise RuntimeError("cannot stringify")


def test_serializable_nested_inputs_are_preserved():
    # 126 arrays plus the inputs object fit Prisma's 127-container limit.
    nested: object = "leaf"
    for _ in range(126):
        nested = [nested]

    assert SafeJson({"value": nested}).data == {"value": nested}
    assert SafeJson(nested).data == nested


def test_circular_container_falls_back_to_empty_container():
    # A cycle defeats both JSON encoding and the recursive to_dict fallback.
    cycle: list[object] = []
    cycle.append(cycle)

    result = SafeJson({"value": cycle})
    list_result = SafeJson(cycle)

    assert isinstance(result, Json)
    assert isinstance(list_result, Json)
    assert result.data == {}
    assert list_result.data == []


def test_scalar_serialization_error_returns_empty_object():
    result = SafeJson(UnserializableScalar())

    assert result.data == {}

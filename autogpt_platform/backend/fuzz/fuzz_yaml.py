"""load_bounded_yaml, which loads skill frontmatter and YAML files.

Properties:
- it raises only what its callers catch: yaml.YAMLError, or ValueError (its
  YAMLLimitError, or text with lone surrogates that can't be encoded);
- a document it returns nests at most MAX_YAML_DEPTH levels of containers,
  counted through aliases, and doesn't contain itself.

Input: byte 0 holds options (bit 0 allows anchors and aliases, bit 4 keeps
lone surrogates), the rest is the document.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.bounded_yaml", "yaml"):
    import yaml

    from backend.util.bounded_yaml import MAX_YAML_DEPTH, load_bounded_yaml

# Skill frontmatter's size limit. Its expanded limit is 1 MiB; a smaller one
# keeps each input quick.
MAX_BYTES = 16 * 1024
MAX_EXPANDED_BYTES = 64 * 1024
CONTAINERS = (dict, list, tuple, set, frozenset)


def test_one_input(data: bytes) -> None:
    if not data:
        return
    try:
        document = load_bounded_yaml(
            text(data[1:], surrogates=bool(data[0] & 0x10)),
            subject="fuzz",
            max_bytes=MAX_BYTES,
            max_expanded_bytes=MAX_EXPANDED_BYTES,
            allow_anchors=bool(data[0] & 1),
        )
    except (yaml.YAMLError, ValueError):
        return
    if (depth := _depth(document)) > MAX_YAML_DEPTH:
        raise AssertionError(f"Loaded a document nested {depth} levels deep")


def _depth(value: object) -> int:
    """Levels of containers in ``value``, measuring each shared one once."""
    depths: dict[int, int] = {}
    open_ids: set[int] = set()
    pending: list[tuple[object, bool]] = [(value, False)]
    while pending:
        node, children_measured = pending.pop()
        if not isinstance(node, CONTAINERS):
            continue
        children = [*node.keys(), *node.values()] if isinstance(node, dict) else node
        if children_measured:
            open_ids.discard(id(node))
            depths[id(node)] = 1 + max(
                (depths.get(id(child), 0) for child in children), default=0
            )
        elif id(node) in open_ids:
            raise AssertionError("Loaded a document that contains itself")
        elif id(node) not in depths:
            open_ids.add(id(node))
            pending.append((node, True))
            pending.extend((child, False) for child in children)
    return depths.get(id(value), 0)


if __name__ == "__main__":
    fuzz(test_one_input)

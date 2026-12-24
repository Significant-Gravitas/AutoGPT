from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SNAPSHOTS_HEADER = "snapshots:"
TOP_LEVEL_KEY_RE = re.compile(r"^[A-Za-z_'\"]")
DEP_SECTIONS = frozenset({"dependencies", "optionalDependencies"})


@dataclass(frozen=True)
class DepNode:
    base: str
    peers: tuple[DepNode, ...] = ()


@dataclass(frozen=True)
class SnapshotEntry:
    raw_key: str
    node: DepNode
    header_value: str
    deps: dict[str, dict[str, str]]
    transitive_peers: tuple[str, ...]
    other_lines: tuple[str, ...]


def unquote_yaml_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        inner = value[1:-1]
        if value[0] == "'":
            return inner.replace("''", "'")
        return inner
    return value


def parse_dep_node(raw: str) -> DepNode:
    text = unquote_yaml_scalar(raw)
    if not text:
        raise ValueError("empty dependency key")
    first_paren = text.find("(")
    if first_paren == -1:
        if ")" in text:
            raise ValueError(f"unmatched ')' in dependency key: {raw!r}")
        return DepNode(base=text)

    base = text[:first_paren]
    if not base or any(ch.isspace() for ch in base):
        raise ValueError(f"invalid dependency base in key: {raw!r}")

    peers: list[DepNode] = []
    i = first_paren
    while i < len(text):
        if text[i] != "(":
            raise ValueError(f"unexpected character after peer suffix in key: {raw!r}")
        depth = 0
        start = i + 1
        end = -1
        for j in range(i, len(text)):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end == -1:
            raise ValueError(f"unclosed '(' in dependency key: {raw!r}")
        group = text[start:end]
        if not group:
            raise ValueError(f"empty peer suffix group in key: {raw!r}")
        peers.append(parse_dep_node(group))
        i = end + 1

    return DepNode(base=base, peers=tuple(peers))


def parse_dep_ref(alias: str, raw_value: str) -> DepNode:
    value = unquote_yaml_scalar(raw_value)
    if value.startswith("npm:"):
        return parse_dep_node(value[4:])
    return parse_dep_node(f"{alias}@{value}")


def split_lockfile_sections(text: str) -> tuple[str, list[str], str]:
    lines = text.splitlines(keepends=True)
    starts = [
        i for i, line in enumerate(lines) if line.rstrip("\r\n") == SNAPSHOTS_HEADER
    ]
    if len(starts) != 1:
        raise ValueError(
            f"expected exactly one top-level '{SNAPSHOTS_HEADER}' section, found {len(starts)}"
        )
    start = starts[0]
    end = len(lines)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.strip() and not line.startswith(" ") and TOP_LEVEL_KEY_RE.match(line):
            end = i
            break
    return "".join(lines[: start + 1]), lines[start + 1 : end], "".join(lines[end:])


def _split_mapping_line(line: str) -> tuple[str, str]:
    stripped = line.strip()
    in_quote: str | None = None
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if in_quote:
            if ch == in_quote:
                if in_quote == "'" and i + 1 < len(stripped) and stripped[i + 1] == "'":
                    i += 2
                    continue
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == ":" and (i + 1 == len(stripped) or stripped[i + 1] == " "):
                return stripped[:i], stripped[i + 1 :].strip()
        i += 1
    raise ValueError(f"invalid YAML mapping line in snapshots: {line!r}")


def parse_snapshots(lines: list[str]) -> list[SnapshotEntry]:
    entries: list[SnapshotEntry] = []
    seen_keys: set[str] = set()
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.rstrip("\r\n")
        if not stripped.strip():
            i += 1
            continue
        if not stripped.startswith("  ") or stripped.startswith("   "):
            raise ValueError(f"unexpected indentation in snapshots: {raw_line!r}")
        raw_key, header_value = _split_mapping_line(stripped)
        if raw_key in seen_keys:
            raise ValueError(f"duplicate snapshot key: {raw_key!r}")
        seen_keys.add(raw_key)
        node = parse_dep_node(raw_key)
        i += 1

        deps: dict[str, dict[str, str]] = {}
        transitive_peers: list[str] = []
        other_lines: list[str] = []
        current_section: str | None = None

        while i < len(lines):
            body_raw = lines[i]
            body = body_raw.rstrip("\r\n")
            if not body.strip():
                i += 1
                continue
            if not body.startswith("   "):
                break
            indent = len(body) - len(body.lstrip(" "))
            if indent == 4:
                section_name, section_val = _split_mapping_line(body)
                if section_name in DEP_SECTIONS and section_val == "":
                    if section_name in deps:
                        raise ValueError(
                            f"duplicate section {section_name!r} in snapshot {raw_key!r}"
                        )
                    deps[section_name] = {}
                    current_section = section_name
                elif section_name == "transitivePeerDependencies" and section_val == "":
                    current_section = "transitivePeerDependencies"
                else:
                    current_section = None
                    other_lines.append(body)
            elif indent == 6 and current_section in DEP_SECTIONS:
                alias, val = _split_mapping_line(body)
                unquoted_alias = unquote_yaml_scalar(alias)
                if unquoted_alias in deps[current_section]:
                    raise ValueError(
                        f"duplicate dependency {unquoted_alias!r} in snapshot {raw_key!r}"
                    )
                deps[current_section][unquoted_alias] = val
            elif (
                indent == 6
                and current_section == "transitivePeerDependencies"
                and body.lstrip().startswith("- ")
            ):
                transitive_peers.append(body.lstrip()[2:].strip())
            else:
                other_lines.append(body)
            i += 1

        entries.append(
            SnapshotEntry(
                raw_key=raw_key,
                node=node,
                header_value=header_value,
                deps=deps,
                transitive_peers=tuple(transitive_peers),
                other_lines=tuple(other_lines),
            )
        )
    return entries


def _canonical_variant_key(node: DepNode) -> str:
    if not node.peers:
        return node.base
    peer_keys = sorted(_canonical_variant_key(peer) for peer in node.peers)
    return f"{node.base}({')('.join(peer_keys)})"


def _build_dependency_graph(
    entries: list[SnapshotEntry],
) -> dict[str, set[tuple[str, str]]]:
    graph: dict[str, set[tuple[str, str]]] = {}
    for entry in entries:
        edges = graph.setdefault(_canonical_variant_key(entry.node), set())
        for peer in entry.node.peers:
            edges.add((_canonical_variant_key(peer), peer.base))
        for section_map in entry.deps.values():
            for alias, raw_val in section_map.items():
                try:
                    dep_node = parse_dep_ref(alias, raw_val)
                except ValueError:
                    continue
                edges.add((_canonical_variant_key(dep_node), dep_node.base))
    return graph


def _reaches_ancestor(
    start_variant: DepNode,
    ancestors: frozenset[str],
    graph: dict[str, set[tuple[str, str]]],
) -> bool:
    if not ancestors:
        return False
    seen: set[str] = set()
    stack = list(graph.get(_canonical_variant_key(start_variant), ()))
    while stack:
        variant_key, base = stack.pop()
        if base in ancestors:
            return True
        if variant_key in seen:
            continue
        seen.add(variant_key)
        stack.extend(graph.get(variant_key, ()))
    return False


def _expanded_matches_canonical_minus_cycle(
    expanded: DepNode,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestors: frozenset[str],
) -> bool:
    if not ancestors:
        return False
    next_ancestors = ancestors | {expanded.base}
    for canon in snapshot_variants.get(expanded.base, ()):
        if not canon.peers:
            continue
        if not _reaches_ancestor(canon, ancestors, graph):
            continue
        omitted = [peer for peer in canon.peers if peer.base in ancestors]
        kept = [peer for peer in canon.peers if peer.base not in ancestors]
        if omitted and _peer_lists_equivalent(
            kept, list(expanded.peers), snapshot_variants, graph, next_ancestors
        ):
            return True
        if _peer_lists_equivalent(
            list(canon.peers),
            list(expanded.peers),
            snapshot_variants,
            graph,
            next_ancestors,
        ):
            return True
    return False


def _peer_lists_equivalent(
    peers_a: list[DepNode],
    peers_b: list[DepNode],
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestors: frozenset[str],
) -> bool:
    if len(peers_a) != len(peers_b):
        return False
    sorted_a = sorted(peers_a, key=lambda n: n.base)
    sorted_b = sorted(peers_b, key=lambda n: n.base)
    if any(a.base != b.base for a, b in zip(sorted_a, sorted_b)):
        return False
    return all(
        nodes_equivalent(a, b, snapshot_variants, graph, ancestors)
        for a, b in zip(sorted_a, sorted_b)
    )


def nodes_equivalent(
    a: DepNode,
    b: DepNode,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestors: frozenset[str] = frozenset(),
) -> bool:
    if a.base != b.base:
        return False
    if a == b:
        return True
    if not a.peers and b.peers:
        return _expanded_matches_canonical_minus_cycle(
            b, snapshot_variants, graph, ancestors
        )
    if a.peers and not b.peers:
        return _expanded_matches_canonical_minus_cycle(
            a, snapshot_variants, graph, ancestors
        )
    if len(a.peers) != len(b.peers):
        return False
    return _peer_lists_equivalent(
        list(a.peers), list(b.peers), snapshot_variants, graph, ancestors | {a.base}
    )


def _entries_equivalent(
    before: SnapshotEntry,
    after: SnapshotEntry,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
) -> bool:
    if not nodes_equivalent(before.node, after.node, snapshot_variants, graph):
        return False
    if before.header_value != after.header_value:
        return False
    if before.transitive_peers != after.transitive_peers:
        return False
    if before.other_lines != after.other_lines:
        return False
    if set(before.deps.keys()) != set(after.deps.keys()):
        return False
    for section, before_map in before.deps.items():
        after_map = after.deps[section]
        if set(before_map.keys()) != set(after_map.keys()):
            return False
        for alias, before_val in before_map.items():
            after_val = after_map[alias]
            if before_val == after_val:
                continue
            try:
                node_a = parse_dep_ref(alias, before_val)
                node_b = parse_dep_ref(alias, after_val)
            except ValueError:
                return False
            if not nodes_equivalent(node_a, node_b, snapshot_variants, graph):
                return False
    return True


def compare_lockfiles(before_text: str, after_text: str) -> str | None:
    """Return None if two pnpm-lock.yaml contents differ only by cyclic peer
    suffix spelling, or a human-readable reason string if anything else changed.
    """
    if before_text == after_text:
        return None
    before_prefix, before_snaps_lines, before_suffix = split_lockfile_sections(
        before_text
    )
    after_prefix, after_snaps_lines, after_suffix = split_lockfile_sections(after_text)

    if before_prefix != after_prefix:
        return "lockfile changed before the snapshots section"
    if before_suffix != after_suffix:
        return "lockfile changed after the snapshots section"

    before_entries = parse_snapshots(before_snaps_lines)
    after_entries = parse_snapshots(after_snaps_lines)
    if len(before_entries) != len(after_entries):
        return f"snapshot count changed: {len(before_entries)} -> {len(after_entries)}"

    snapshot_variants: dict[str, list[DepNode]] = {}
    for entry in before_entries:
        snapshot_variants.setdefault(entry.node.base, []).append(entry.node)
    graph = _build_dependency_graph(before_entries)

    after_by_raw = {entry.raw_key: entry for entry in after_entries}
    unmatched_before: list[SnapshotEntry] = []
    matched_after_keys: set[str] = set()

    for b_entry in before_entries:
        a_entry = after_by_raw.get(b_entry.raw_key)
        if a_entry is not None:
            if not _entries_equivalent(b_entry, a_entry, snapshot_variants, graph):
                return f"snapshot {b_entry.raw_key!r} changed"
            matched_after_keys.add(a_entry.raw_key)
        else:
            unmatched_before.append(b_entry)

    unmatched_after = [e for e in after_entries if e.raw_key not in matched_after_keys]
    if len(unmatched_before) != len(unmatched_after):
        return "snapshot keys could not be paired 1-to-1"

    unmatched_after_by_base: dict[str, list[SnapshotEntry]] = {}
    for a_entry in unmatched_after:
        unmatched_after_by_base.setdefault(a_entry.node.base, []).append(a_entry)

    for b_entry in unmatched_before:
        candidates = unmatched_after_by_base.get(b_entry.node.base, [])
        match_index = next(
            (
                idx
                for idx, a_entry in enumerate(candidates)
                if _entries_equivalent(b_entry, a_entry, snapshot_variants, graph)
            ),
            None,
        )
        if match_index is None:
            return f"snapshot {b_entry.raw_key!r} has no cyclic-peer-equivalent entry after re-resolution"
        candidates.pop(match_index)

    return None


def _run_git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def main() -> int:
    pkg_diff = _run_git("diff", "--exit-code", "--", "package.json")
    if pkg_diff.returncode != 0:
        sys.stdout.write(pkg_diff.stdout)
        sys.stderr.write(pkg_diff.stderr)
        sys.stderr.write("package.json changed during dependency-trust resolution.\n")
        return 1

    lock_diff = _run_git("diff", "--exit-code", "--", "pnpm-lock.yaml")
    if lock_diff.returncode == 0:
        return 0

    rel_path = _run_git("ls-files", "--full-name", "--", "pnpm-lock.yaml")
    if rel_path.returncode != 0 or not rel_path.stdout.strip():
        sys.stdout.write(lock_diff.stdout)
        sys.stderr.write("failed to locate pnpm-lock.yaml in git.\n")
        return 1

    git_path = rel_path.stdout.strip().splitlines()[0]
    before = _run_git("show", f"HEAD:{git_path}")
    if before.returncode != 0:
        sys.stdout.write(lock_diff.stdout)
        sys.stderr.write(before.stderr)
        return 1

    after_text = Path("pnpm-lock.yaml").read_text(encoding="utf-8")
    try:
        reason = compare_lockfiles(before.stdout, after_text)
    except ValueError as exc:
        reason = f"could not parse lockfile diff: {exc}"

    if reason is None:
        print(
            "pnpm-lock.yaml differed only in cyclic peer-suffix spelling "
            "(known pnpm resolution-order non-determinism); no packages or "
            "resolved versions changed."
        )
        return 0

    sys.stdout.write(lock_diff.stdout)
    sys.stderr.write(f"pnpm-lock.yaml changed: {reason}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

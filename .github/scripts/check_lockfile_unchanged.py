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
    head = value.split("(", 1)[0]
    start = 1 if head.startswith("@") else 0
    sep = head.find("@", start)
    if sep > start and ":" not in head[:sep]:
        return parse_dep_node(value)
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
        transitive_seen = False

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
                    if transitive_seen:
                        raise ValueError(
                            f"duplicate section {section_name!r} in snapshot {raw_key!r}"
                        )
                    transitive_seen = True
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


def _variant_key_reaches_ancestor(
    variant_key: str,
    ancestor_variant_keys: frozenset[str],
    graph: dict[str, set[tuple[str, str]]],
) -> bool:
    if not ancestor_variant_keys:
        return False
    seen: set[str] = set()
    stack = list(graph.get(variant_key, ()))
    while stack:
        current_key, _base = stack.pop()
        if current_key in ancestor_variant_keys:
            return True
        if current_key in seen:
            continue
        seen.add(current_key)
        stack.extend(graph.get(current_key, ()))
    return False


def _reaches_ancestor_variant(
    start_variant: DepNode,
    ancestor_variant_keys: frozenset[str],
    graph: dict[str, set[tuple[str, str]]],
) -> bool:
    return _variant_key_reaches_ancestor(
        _canonical_variant_key(start_variant), ancestor_variant_keys, graph
    )


def _expanded_matches_canonical_minus_cycle(
    expanded: DepNode,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestor_bases: frozenset[str],
    ancestor_variant_keys: frozenset[str],
    allowed_rewrites: dict[tuple[str, str], bool],
) -> bool:
    if not ancestor_bases:
        return False
    if any(not variant.peers for variant in snapshot_variants.get(expanded.base, ())):
        return False
    next_bases = ancestor_bases | {expanded.base}
    next_variant_keys = ancestor_variant_keys | {_canonical_variant_key(expanded)}
    for canon in snapshot_variants.get(expanded.base, ()):
        if not canon.peers:
            continue
        if not _reaches_ancestor_variant(canon, ancestor_variant_keys, graph):
            continue
        omitted = [
            peer
            for peer in canon.peers
            if peer.base in ancestor_bases
            and (
                not peer.peers or _canonical_variant_key(peer) in ancestor_variant_keys
            )
        ]
        if not omitted:
            continue
        omitted_ids = {id(peer) for peer in omitted}
        kept = [peer for peer in canon.peers if id(peer) not in omitted_ids]
        if _peer_lists_equivalent(
            kept,
            list(expanded.peers),
            snapshot_variants,
            graph,
            next_bases,
            next_variant_keys,
            allowed_rewrites,
        ):
            return True
    return False


def _peer_lists_equivalent(
    peers_a: list[DepNode],
    peers_b: list[DepNode],
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestor_bases: frozenset[str],
    ancestor_variant_keys: frozenset[str],
    allowed_rewrites: dict[tuple[str, str], bool],
) -> bool:
    if len(peers_a) != len(peers_b):
        return False
    sorted_a = sorted(peers_a, key=lambda n: n.base)
    sorted_b = sorted(peers_b, key=lambda n: n.base)
    if any(a.base != b.base for a, b in zip(sorted_a, sorted_b)):
        return False
    return all(
        nodes_equivalent(
            a,
            b,
            snapshot_variants,
            graph,
            ancestor_bases,
            ancestor_variant_keys,
            allowed_rewrites,
        )
        for a, b in zip(sorted_a, sorted_b)
    )


def _matches_verified_rewrite(
    bare: DepNode,
    expanded: DepNode,
    allowed_rewrites: dict[tuple[str, str], bool],
    bare_is_before: bool,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestor_variant_keys: frozenset[str],
) -> bool:
    if not allowed_rewrites:
        return False
    if any(not variant.peers for variant in snapshot_variants.get(bare.base, ())):
        return False
    expanded_key = _canonical_variant_key(expanded)
    for before_key, after_key in allowed_rewrites:
        target_key = after_key if bare_is_before else before_key
        if (
            target_key == expanded_key
            and target_key.startswith(f"{bare.base}(")
            and _variant_key_reaches_ancestor(before_key, ancestor_variant_keys, graph)
        ):
            return True
    return False


def nodes_equivalent(
    a: DepNode,
    b: DepNode,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    ancestor_bases: frozenset[str] = frozenset(),
    ancestor_variant_keys: frozenset[str] = frozenset(),
    allowed_rewrites: dict[tuple[str, str], bool] | None = None,
) -> bool:
    rewrites = allowed_rewrites or {}
    if a.base != b.base:
        return False
    if a == b:
        return True
    if not a.peers and b.peers:
        if ancestor_bases and _matches_verified_rewrite(
            a, b, rewrites, True, snapshot_variants, graph, ancestor_variant_keys
        ):
            return True
        return _expanded_matches_canonical_minus_cycle(
            b, snapshot_variants, graph, ancestor_bases, ancestor_variant_keys, rewrites
        )
    if a.peers and not b.peers:
        if ancestor_bases and _matches_verified_rewrite(
            b, a, rewrites, False, snapshot_variants, graph, ancestor_variant_keys
        ):
            return True
        return _expanded_matches_canonical_minus_cycle(
            a, snapshot_variants, graph, ancestor_bases, ancestor_variant_keys, rewrites
        )
    if len(a.peers) != len(b.peers):
        return False
    return _peer_lists_equivalent(
        list(a.peers),
        list(b.peers),
        snapshot_variants,
        graph,
        ancestor_bases | {a.base},
        ancestor_variant_keys | {_canonical_variant_key(a)},
        rewrites,
    )


def _entry_dep_rewrites(
    before: SnapshotEntry,
    after: SnapshotEntry,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    known_rewrites: dict[tuple[str, str], bool],
) -> dict[tuple[str, str], bool] | None:
    """Validate all deps in `before` vs `after`; return newly referenced
    rewrite pairs (or None if any dependency differs incompatibly).
    """
    if set(before.deps.keys()) != set(after.deps.keys()):
        return None
    local_rewrites: dict[tuple[str, str], bool] = {}
    for section, before_map in before.deps.items():
        after_map = after.deps[section]
        if set(before_map.keys()) != set(after_map.keys()):
            return None
        for alias, before_val in before_map.items():
            after_val = after_map[alias]
            if before_val == after_val:
                continue
            try:
                node_a = parse_dep_ref(alias, before_val)
                node_b = parse_dep_ref(alias, after_val)
            except ValueError:
                return None
            pair = (_canonical_variant_key(node_a), _canonical_variant_key(node_b))
            if pair in known_rewrites:
                local_rewrites[pair] = True
                continue
            if not nodes_equivalent(
                node_a,
                node_b,
                snapshot_variants,
                graph,
            ):
                return None
            local_rewrites[pair] = True
    return local_rewrites


def _entries_equivalent(
    before: SnapshotEntry,
    after: SnapshotEntry,
    snapshot_variants: dict[str, list[DepNode]],
    graph: dict[str, set[tuple[str, str]]],
    known_rewrites: dict[tuple[str, str], bool] | None = None,
) -> bool:
    if before.header_value != after.header_value:
        return False
    if before.transitive_peers != after.transitive_peers:
        return False
    if before.other_lines != after.other_lines:
        return False
    rewrites = known_rewrites or {}
    local_rewrites = _entry_dep_rewrites(
        before, after, snapshot_variants, graph, rewrites
    )
    if local_rewrites is None:
        return False
    # For a snapshot key itself, allow a propagated bare->expanded rewrite only
    # when that exact verified rewrite pair appears in this entry's own deps.
    propagated = {k: v for k, v in local_rewrites.items() if k in rewrites}
    return nodes_equivalent(
        before.node, after.node, snapshot_variants, graph, allowed_rewrites=propagated
    )


def _validate_dependency_bijection(
    paired_entries: list[tuple[SnapshotEntry, SnapshotEntry]],
) -> str | None:
    """Verify every changed dependency edge respects the 1-to-1 snapshot map.

    A legitimate cyclic peer-suffix rewrite renames a snapshot key 1-to-1 and
    updates references to point at its paired snapshot. Switching a dependency
    edge from one concrete snapshot to a different snapshot violates this map
    even when peer suffixes are cyclic-equivalent.
    """
    snapshot_map: dict[str, str] = {}
    reverse_map: dict[str, str] = {}
    for b_entry, a_entry in paired_entries:
        b_key = _canonical_variant_key(b_entry.node)
        a_key = _canonical_variant_key(a_entry.node)
        if b_key in snapshot_map:
            return f"duplicate canonical snapshot key in before lockfile: {b_key!r}"
        if a_key in reverse_map:
            return f"duplicate canonical snapshot key in after lockfile: {a_key!r}"
        snapshot_map[b_key] = a_key
        reverse_map[a_key] = b_key

    for b_key, a_key in snapshot_map.items():
        if a_key != b_key and a_key in snapshot_map:
            return (
                f"snapshot {b_key!r} remapped to existing canonical snapshot "
                f"key {a_key!r}"
            )

    for b_entry, a_entry in paired_entries:
        for section, before_map in b_entry.deps.items():
            after_map = a_entry.deps[section]
            for alias, before_val in before_map.items():
                after_val = after_map[alias]
                if before_val == after_val:
                    try:
                        k_a = _canonical_variant_key(parse_dep_ref(alias, before_val))
                    except ValueError:
                        continue
                    if k_a in snapshot_map and snapshot_map[k_a] != k_a:
                        return (
                            f"dependency {alias!r} in snapshot {b_entry.raw_key!r} "
                            f"still references remapped snapshot {k_a!r}"
                        )
                    continue
                node_a = parse_dep_ref(alias, before_val)
                node_b = parse_dep_ref(alias, after_val)
                k_a = _canonical_variant_key(node_a)
                k_b = _canonical_variant_key(node_b)
                if k_a == k_b:
                    if k_a in snapshot_map and snapshot_map[k_a] != k_a:
                        return (
                            f"dependency {alias!r} in snapshot {b_entry.raw_key!r} "
                            f"still references remapped snapshot {k_a!r}"
                        )
                    continue
                if (k_a in snapshot_map or k_b in reverse_map) and (
                    snapshot_map.get(k_a) != k_b
                ):
                    return (
                        f"dependency {alias!r} in snapshot {b_entry.raw_key!r} "
                        f"switched from {k_a!r} to {k_b!r}"
                    )
    return None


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
    before_canonical_keys: set[str] = set()
    for entry in before_entries:
        snapshot_variants.setdefault(entry.node.base, []).append(entry.node)
        before_canonical_keys.add(_canonical_variant_key(entry.node))
    graph = _build_dependency_graph(before_entries)

    after_by_raw = {entry.raw_key: entry for entry in after_entries}
    pending_before: list[SnapshotEntry] = []
    matched_after_keys: set[str] = set()
    paired_entries: list[tuple[SnapshotEntry, SnapshotEntry]] = []
    verified_rewrites: dict[tuple[str, str], bool] = {}

    for b_entry in before_entries:
        a_entry = after_by_raw.get(b_entry.raw_key)
        if a_entry is not None:
            if b_entry == a_entry:
                matched_after_keys.add(a_entry.raw_key)
                paired_entries.append((b_entry, a_entry))
            else:
                pending_before.append(b_entry)
        else:
            pending_before.append(b_entry)

    # First pass pairs snapshot keys with exact matches whose bodies changed,
    # then unmatched keys, repeating while verified cyclic rewrites propagate.
    same_key_pending = [e for e in pending_before if e.raw_key in after_by_raw]
    diff_key_pending = [e for e in pending_before if e.raw_key not in after_by_raw]

    same_key_raw_keys = {e.raw_key for e in same_key_pending}
    remaining_after_by_base: dict[str, list[SnapshotEntry]] = {}
    for a_entry in after_entries:
        if (
            a_entry.raw_key not in matched_after_keys
            and a_entry.raw_key not in same_key_raw_keys
        ):
            remaining_after_by_base.setdefault(a_entry.node.base, []).append(a_entry)

    progressed = True
    while progressed and (same_key_pending or diff_key_pending):
        progressed = False

        next_same: list[SnapshotEntry] = []
        for b_entry in same_key_pending:
            a_entry = after_by_raw[b_entry.raw_key]
            if _entries_equivalent(
                b_entry, a_entry, snapshot_variants, graph, verified_rewrites
            ):
                matched_after_keys.add(a_entry.raw_key)
                paired_entries.append((b_entry, a_entry))
                progressed = True
            else:
                next_same.append(b_entry)
        same_key_pending = next_same

        next_diff: list[SnapshotEntry] = []
        for b_entry in diff_key_pending:
            b_canon = _canonical_variant_key(b_entry.node)
            candidates = remaining_after_by_base.get(b_entry.node.base, [])
            match_index = next(
                (
                    idx
                    for idx, a_entry in enumerate(candidates)
                    if (
                        _canonical_variant_key(a_entry.node) == b_canon
                        or _canonical_variant_key(a_entry.node)
                        not in before_canonical_keys
                    )
                    and _entries_equivalent(
                        b_entry, a_entry, snapshot_variants, graph, verified_rewrites
                    )
                ),
                None,
            )
            if match_index is not None:
                a_entry = candidates.pop(match_index)
                matched_after_keys.add(a_entry.raw_key)
                paired_entries.append((b_entry, a_entry))
                before_key = _canonical_variant_key(b_entry.node)
                after_key = _canonical_variant_key(a_entry.node)
                if before_key != after_key:
                    verified_rewrites[(before_key, after_key)] = True
                    progressed = True
            else:
                next_diff.append(b_entry)
        diff_key_pending = next_diff

    if same_key_pending:
        return f"snapshot {same_key_pending[0].raw_key!r} changed"
    if diff_key_pending:
        return (
            f"snapshot {diff_key_pending[0].raw_key!r} has no "
            "cyclic-peer-equivalent entry after re-resolution"
        )
    if len(matched_after_keys) != len(after_entries):
        return "snapshot keys could not be paired 1-to-1"

    return _validate_dependency_bijection(paired_entries)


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
    if lock_diff.returncode != 1:
        sys.stdout.write(lock_diff.stdout)
        sys.stderr.write(lock_diff.stderr)
        sys.stderr.write(
            f"git diff failed for pnpm-lock.yaml with exit code {lock_diff.returncode}.\n"
        )
        return 1

    rel_path = _run_git("ls-files", "--full-name", "--", "pnpm-lock.yaml")
    if rel_path.returncode != 0 or not rel_path.stdout.strip():
        sys.stdout.write(lock_diff.stdout)
        sys.stderr.write("failed to locate pnpm-lock.yaml in git.\n")
        return 1

    git_path = rel_path.stdout.strip().splitlines()[0]
    before = subprocess.run(
        ["git", "show", f"HEAD:{git_path}"], capture_output=True, check=False
    )
    if before.returncode != 0:
        sys.stdout.write(lock_diff.stdout)
        sys.stderr.write(before.stderr.decode("utf-8", "replace"))
        return 1

    try:
        before_text = before.stdout.decode("utf-8")
        after_text = Path("pnpm-lock.yaml").read_bytes().decode("utf-8")
        reason = compare_lockfiles(before_text, after_text)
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

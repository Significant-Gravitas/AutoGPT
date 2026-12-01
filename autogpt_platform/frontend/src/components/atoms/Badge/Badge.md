# Badge

Use for a static status or label pill that nobody clicks. Use `RunStatusBadge` for a run's status string (it picks the colour and label for you), `ToggleChip` for a pill that toggles a filter, and a small `Text` when the label needs no pill at all.

## Two families, each with its own sizes

`Badge` is two components behind one name. The `variant` decides the family, and `size` takes only that family's sizes; TypeScript rejects a size from the other family.

| Family                       | `variant`                                      | `size`                                     |
| ---------------------------- | ---------------------------------------------- | ------------------------------------------ |
| Tints: pale fill, a `<span>` | `success`, `error`, `warning`, `info`          | `small`, `medium` (default)                |
| Chips: bordered, a `<div>`   | `solid`, `secondary`, `destructive`, `outline` | `default` (default), `tiny`, `tiny-normal` |

- Tints are the house badge: about 50 of 64 call sites. `info` (about 30) is the neutral grey label, such as a count, a name or a measurement; `success`, `warning` and `error` say a state.
- Most tints set `size="small"` (about 30); the default `medium` is one step larger.
- Chips are rare (about 7 sites) and come from the legacy badge they replaced. The one pattern worth copying is `outline` with `size="tiny-normal"` for parameter tags in a dense list (the MCP tool dialog); otherwise use a tint.
- There is no `default`, `primary`, `ghost` or `neutral` variant. A neutral label is `info`.

## Examples

Correct:

```tsx
<Badge variant="warning" size="small">
  Needs setup
</Badge>
```

Incorrect: a chip size on a tint, and the colour painted on through `className`. The tint family takes only `small` and `medium`, and its colour comes from the variant.

```tsx wrong
<Badge
  variant="info"
  size="tiny"
  className="bg-accent-surface text-accent-strong"
>
  Beta
</Badge>
```

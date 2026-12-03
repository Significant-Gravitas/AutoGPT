# Text

Use for every piece of copy. Use `Label` for a bare form label tied to a control, `Link` for text that navigates, and `OverflowText` for one line that truncates with a tooltip. `Input` and `Select` draw their own labels.

## Variant

The variant is the type role: it sets size, family, weight and the default tag.

```
Is it a heading?
 ├── A page or auth-card title → variant="h3" (28px); a section or panel title → variant="h4" (22px)
 ├── A small heading in Poppins → variant="h5" (16px)
 └── A display heading or a big number (marketing, onboarding, a balance) → variant="h2", variant="h1", variant="hero"
Is it body copy or a UI string? → variant="body" (14px), the default for running text
Is it secondary detail: a timestamp, count, hint or caption? → variant="small" (12px)
Does it need a bit more weight than body (a row title, a field label)? → variant="large" (16px)
Is it an uppercase kicker above a heading? → variant="eyebrow"
```

- `small` (about 900 call sites) and `body` (about 870) are four in five uses. `large` has about 145, `h4` about 60, `h3` about 40.
- `body-md` (15px), `body-sm` (13px), `lead` (20px), `heading-md`, `caption-sm`, `tiny` and `label` exist for specific screens; each has fewer than 35 call sites. Reach for them only to match a neighbour.
- Change the tag with `as` (`as="span"`, `as="h2"`), never by picking a heading variant for its tag. `size` swaps the look while keeping the variant's tag; it has about 12 call sites, so prefer `as`.

## Tone and the other props

- No tone is `foreground-base`, the strongest text. `tone="muted"` (about 580 sites) is the usual grey for secondary copy; `tone="secondary"` (about 330) is a step darker; `tone="error"` and `tone="danger"` for error copy.
- `weight`, `leading`, `tracking`, `align`, `mono` and `tabular` change one thing over the variant. Use `tabular` for numbers that update, `mono` for IDs.
- `className` is for layout and truncation only (`truncate`, `line-clamp-2`, margins). Never a size, weight or colour class.

## Examples

Correct:

```tsx
<Text variant="small" weight="medium" tone="muted" tabular>
  Last run 2h ago
</Text>
```

Incorrect: a raw element styled by hand, so a token change never reaches it.

```tsx wrong
<p className="text-xs text-gray-500 font-medium">Last run 2h ago</p>
```

Incorrect: `Text` restyled through `className`; pick the variant and tone instead.

```tsx wrong
<Text variant="body" className="text-xs text-foreground-tertiary">
  Last run 2h ago
</Text>
```

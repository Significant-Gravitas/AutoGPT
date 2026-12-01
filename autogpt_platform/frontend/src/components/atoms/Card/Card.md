# Card

Use for a box that groups related content on a page: a settings section, an output panel, a list of help rows. It has 28 call sites, so check the page you are on first; many surfaces draw their own box. Use `Dialog` or `Sheet` for content over the page, `AttentionCard` for a notice that asks the person to act, and `Alert` for an inline banner.

## Variant

```
Is it a section with a title and body (settings, an output panel)?
 ├── Yes → variant="outlined" with CardHeader, CardTitle and CardContent
 └── No
      ├── A short list of help rows under a form → variant="panel" with <CardContent padding="none">
      └── A floating box with its own padding (an auth or error card) → the default, no variant
```

- No variant (about 20 call sites) is a white box with `shadow-md` and 24px padding of its own. Put content straight inside it; `CardHeader` and `CardContent` would add their own 24px on top.
- `variant="outlined"` (5 sites) is a 1px border with a 16px radius and no padding of its own: its padding comes from `CardHeader` (24px) and `CardContent` (24px sides and bottom).
- `variant="panel"` (3 sites, the auth help rows) is a small bordered box with an 8px radius and no padding of its own.
- `size="roomy"` raises the default card's padding to 32px, for a card that is the whole page (1 call site, the auth code error page).
- `CardTitle` is a semibold `<h3>`; `CardDescription` is muted body text.

`className` on `Card` is for layout: width, margin, `overflow-hidden`. Never a background, border, radius or shadow class.

## Examples

Correct:

```tsx
<Card variant="outlined">
  <CardHeader>
    <CardTitle>Timezone</CardTitle>
    <CardDescription>Schedules run in this timezone.</CardDescription>
  </CardHeader>
  <CardContent>
    <Text variant="body">Europe/London</Text>
  </CardContent>
</Card>
```

Incorrect: the default card restyled into an outlined one by hand, with a header part doubling its padding.

```tsx wrong
<Card className="rounded-2xl border border-border-strong shadow-none">
  <CardHeader>
    <CardTitle>Timezone</CardTitle>
  </CardHeader>
</Card>
```

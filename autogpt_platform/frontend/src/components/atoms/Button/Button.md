# Button

Use for every action a person clicks. For text that navigates inside a sentence, use the `Link` atom; for a button that navigates, pass `as="NextLink"` and `href`. For a filter chip that stays pressed, use `ToggleChip`. Never render a raw `<button>` with your own classes.

## Variant

```
Is it the one main action of the view or dialog (Save, Run, Continue)?
 ├── Yes → variant="primary" (the default when you pass no variant)
 └── No
      ├── Does it delete, remove or end something? → variant="destructive"
      ├── Is it an icon with no label?
      │    ├── Standalone, needs a box → variant="icon" size="icon"
      │    └── Inside a row, card or toolbar → variant="ghost" size="icon-sm" (or icon-xs, icon-2xs)
      ├── Is it a quiet action inside a row or toolbar? → variant="ghost"
      └── Everything else (Cancel, Back, Edit) → variant="secondary"
```

- `variant="secondary"` is the most used (about 310 call sites); `variant="primary"` about 190, plus about 65 that pass no variant. One primary per view: two primaries means the view has no main action.
- `variant="outline"` (about 60 sites) is a transparent box with a strong border. Pick `secondary` unless the buttons beside yours are outline.
- Rare, for one job each: `link` (a text button in copy, with `size="inline"`), `toggle` (pressed state through `aria-pressed`), `tray` (the chat composer's toolbar), `floating` (over a cover image), `brand` (an upgrade call to action), `warning` (go ahead despite a warning), `success` (an action that just worked, such as Copied).
- `compact-primary`, `compact-outline`, `compact-ghost`, `compact-destructive` and the `compact*` sizes are legacy (about 55 call sites). Never use them in new code.

## Size, shape, tone, icons

- `size="small"` (36px) is what more than half the call sites set (about 525). The default `large` (46px, about 215 sites) is common in library and chat dialogs; match the buttons beside yours. `size="row"` (32px) and `size="xs"` (28px) are for actions inside a list row or card.
- `shape` defaults to `pill`, except on the `toggle` and `floating` variants, which default to `sharp`, and on `link`, which has no box and so no shape. Set `shape="soft"`, `"rounded"` or `"sharp"` only to match a container's corners. Never set a radius class.
- `tone="quiet"` on a ghost button greys it until hover; `tone="quiet-danger"` turns it red on hover for remove actions.
- `leadingIcon` takes a Hugeicon and sizes it to the button. `leftIcon` (a ReactNode) is the older prop: use `leadingIcon` in new code. `rightIcon` is still a ReactNode.
- An icon-only button needs `aria-label`. With `variant="icon"` or size `icon-sm`, `icon-xs` or `icon-2xs` it shows that label as a tooltip; `size="icon"` on another variant does not.
- `loading` shows a spinner and disables the button; do not swap the label for your own spinner.

## Examples

Correct:

```tsx
<Button variant="secondary" size="row" shape="soft" leadingIcon={Add01Icon}>
  Add step
</Button>
```

Incorrect: the look is rebuilt with classes instead of `size` and `shape`, and the icon goes through the older `leftIcon`.

```tsx wrong
<Button
  variant="secondary"
  className="text-sm h-8 rounded-lg px-3"
  leftIcon={<Icon icon={Add01Icon} size={16} />}
>
  Add step
</Button>
```

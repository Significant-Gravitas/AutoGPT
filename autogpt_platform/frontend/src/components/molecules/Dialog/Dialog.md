# Dialog

Use for a centred modal with a title, content and a footer of actions; below the `lg` breakpoint it renders as a bottom drawer by itself. Use `Sheet` for a panel that slides in from an edge, `FullscreenDialog` for a view that covers the page, and `Popover` for a small panel anchored to its trigger. Never build a modal from `@radix-ui/react-dialog` or a fixed `<div>`.

## Parts and props

- `Dialog` takes `title`; put the body in `Dialog.Content` and the actions in `Dialog.Footer`, inside the content. The close button is drawn for you.
- Open state: most call sites (about 135 of 156) pass `controlled={{ isOpen, set }}` and open it from their own button. `Dialog.Trigger` wraps one child that opens it on click (about 30 sites).
- `forceOpen` hides the close button and ignores Escape and outside clicks: only for a step the person must finish.

## Width

Width is set today with the `styling` prop, a style object (about 115 of 156 call sites): `styling={{ maxWidth: "32rem" }}`. The common values are `32rem`, `28rem` and `30rem`. It sizes the modal only; the drawer below `lg` is always full width. Do not put a width class in `className` (4 call sites do), so every dialog sizes one way.

The content has a `min-width` of 40% of the viewport, which beats a smaller `maxWidth`. For a dialog that must stay narrower than that on wide screens, add `minWidth: "auto"`: `styling={{ maxWidth: "28rem", minWidth: "auto" }}`.

## Variant

- `variant="default"` (no prop) is the large modal with a Poppins title and a 24px radius. Most dialogs use it.
- `variant="compact"` is the dense neutral style for in-app forms and confirmations: smaller radius, tighter padding, a sans title, a smaller close button. About 17 call sites, in the team, billing and paywall flows. Prefer it for a new confirm or short form.

## Footer actions

The action that does the thing goes last (the footer aligns right), with Cancel before it as `<Button variant="secondary">`. A destructive confirm is `<Button variant="destructive">`; any other is the primary default. That is what the confirm dialogs in the library and schedule views do.

## Examples

Correct:

```tsx
<Dialog
  variant="compact"
  title="Delete this schedule?"
  styling={{ maxWidth: "28rem", minWidth: "auto" }}
  controlled={{ isOpen, set: setIsOpen }}
>
  <Dialog.Content>
    <Text variant="body" tone="secondary">
      The workflow stops running on this schedule.
    </Text>
    <Dialog.Footer>
      <Button variant="secondary" size="small" onClick={() => setIsOpen(false)}>
        Cancel
      </Button>
      <Button
        variant="destructive"
        size="small"
        loading={isDeleting}
        onClick={onDelete}
      >
        Delete
      </Button>
    </Dialog.Footer>
  </Dialog.Content>
</Dialog>
```

Incorrect: width set with a class, an invented `size` prop, and the footer outside `Dialog.Content`, where it renders on the page itself, open or closed.

```tsx wrong
<Dialog title="Delete this schedule?" size="sm" className="max-w-md">
  <Dialog.Content>…</Dialog.Content>
  <Dialog.Footer>…</Dialog.Footer>
</Dialog>
```

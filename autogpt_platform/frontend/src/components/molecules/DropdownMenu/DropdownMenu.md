# DropdownMenu

Use for a menu of actions opened from a trigger: a row's "more" button, an account menu, a sort or install choice that runs right away. Use `Select` when the choice is a form value that stays shown, `Popover` for free content such as a form or a list with search, and `SecondaryMenu` parts only inside right-click (context) menus.

## Parts

- `DropdownMenu` > `DropdownMenuTrigger asChild` > a `Button`, then `DropdownMenuContent` > items. All but one of the 29 triggers pass `asChild`; without it Radix wraps your button in another `<button>`.
- `DropdownMenuContent` renders in a portal already; do not wrap it in `DropdownMenuPortal`. Pass `align="end"` when the trigger sits at the right edge of a row.
- `DropdownMenuItem` runs its action in `onSelect` (about 30 of 62 items; the rest use `onClick`, which also works). `onSelect` fires for keyboard selection too, and the menu closes after it.
- A destructive item (delete, remove, fire) takes a tone: red text with a red wash on focus. `tone="danger"` is the brighter red, `tone="error-strong"` the darker; each has one call site today (delete a file, fire an expert), so match the menus near yours. Put it last, after a `DropdownMenuSeparator`. Items have no `variant`.
- `DropdownMenuCheckboxItem` and `DropdownMenuRadioGroup` with `DropdownMenuRadioItem` are for a setting toggled from the menu. `DropdownMenuLabel` titles a group; `DropdownMenuSub` nests a submenu.
- The trigger for a row menu is an icon-only `Button` with an `aria-label`, which gives it a tooltip too.

## Examples

Correct:

```tsx
<DropdownMenu>
  <DropdownMenuTrigger asChild>
    <Button variant="ghost" size="icon-sm" aria-label="Schedule actions">
      <Icon icon={MoreHorizontalIcon} size={16} />
    </Button>
  </DropdownMenuTrigger>
  <DropdownMenuContent align="end">
    <DropdownMenuItem onSelect={onEdit}>Edit</DropdownMenuItem>
    <DropdownMenuSeparator />
    <DropdownMenuItem tone="danger" onSelect={onDelete}>
      Delete
    </DropdownMenuItem>
  </DropdownMenuContent>
</DropdownMenu>
```

Incorrect: a raw `<button>` trigger with no accessible name, and the destructive item coloured by hand instead of with its tone.

```tsx wrong
<DropdownMenu>
  <DropdownMenuTrigger asChild>
    <button className="rounded p-1 hover:bg-surface-hover">
      <Icon icon={MoreHorizontalIcon} />
    </button>
  </DropdownMenuTrigger>
  <DropdownMenuContent>
    <DropdownMenuItem className="text-error" onSelect={onDelete}>
      Delete
    </DropdownMenuItem>
  </DropdownMenuContent>
</DropdownMenu>
```

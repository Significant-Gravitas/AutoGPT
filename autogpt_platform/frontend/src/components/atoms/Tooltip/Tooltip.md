# Tooltip

Use for a short hover or focus hint on a trigger you already render: a few words, never a sentence a person needs to act. Use `InformationTooltip` for an info icon that explains a field, `OverflowText` for a truncated line that shows its full value, and `Popover` for anything clickable or longer than one line. Import from `@/components/atoms/Tooltip/BaseTooltip`.

An icon-only `Button` (`<Button variant="icon">`, or size `icon-sm`, `icon-xs`, `icon-2xs`) already shows its `aria-label` as a tooltip. Do not wrap it in another one.

## Parts and props

- `Tooltip` > `TooltipTrigger asChild` > your element, then `TooltipContent` beside the trigger. `asChild` keeps your element as the trigger; without it Radix adds a `<button>` around your child.
- The trigger must take keyboard focus (a `Button`, a link, a field), because the hint also opens on focus. A bare `<span>` or icon cannot be reached with Tab, so keyboard users never see its tooltip.
- The app root mounts `TooltipProvider` (in `src/app/providers.tsx`), so a tooltip needs no provider of its own. About 19 call sites add one anyway to set a shared `delayDuration` for a group; that is the only reason to add one.
- `Tooltip` opens after 10ms by default. Pass `delayDuration` for a slower one, or `inheritDelay` to take the nearest provider's delay.
- `TooltipContent` renders inline, so a trigger inside an `overflow-hidden` box clips its tooltip. Wrap the content in `TooltipPortal` to escape it (about 17 call sites do).
- `TooltipContent` takes Radix's `side` and `align`. It has no variant: every tooltip is the same dark chip. Never restyle it with `className`.

## Examples

Correct:

```tsx
<Tooltip>
  <TooltipTrigger asChild>
    <Button
      variant="ghost"
      size="small"
      leadingIcon={Clock01Icon}
      onClick={openSchedule}
    >
      Daily
    </Button>
  </TooltipTrigger>
  <TooltipPortal>
    <TooltipContent side="top">Runs every day at 9:00</TooltipContent>
  </TooltipPortal>
</Tooltip>
```

Incorrect: a new provider for one tooltip, a tooltip on an icon button that already has one, and the chip restyled.

```tsx wrong
<TooltipProvider>
  <Tooltip>
    <TooltipTrigger asChild>
      <Button variant="icon" size="icon-sm" aria-label="Delete" />
    </TooltipTrigger>
    <TooltipContent className="bg-surface text-foreground-base">
      Delete
    </TooltipContent>
  </Tooltip>
</TooltipProvider>
```

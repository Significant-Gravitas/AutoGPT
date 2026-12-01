# Select

Use for a labelled single choice from a list of options you pass as data. Use `MultiSelect` to pick several values, `DropdownMenu` for a menu of actions, `Switch` for on/off, and `TabsLine` when the choice swaps the panel below it.

`components/SelectPrimitives` (the Radix parts) is for the few call sites that need a custom trigger, such as a sort menu or the Calendar's month picker. Reach for it only when the atom cannot render what you need.

## Props that decide the look

- `options` is an array of `{ value, label, icon?, disabled?, separator? }`. A `separator: true` entry draws a divider; `renderItem` replaces how each option draws.
- Call sites split about evenly between `size="small"` (36px) and the default `size="medium"` (46px), so there is no house default: give a Select the same size as the `Input`s in its form.
- `label` and `id` are required. Pass `hideLabel` when the row already says what the field is: the label becomes the trigger's `aria-label` (about 15 call sites).
- `error`, `hint` and `labelTooltip` work as on `Input`. The trigger shows `placeholder`, or the label when there is none.

## The error slot and rows

Like `Input`, the field reserves 24px under itself (`mb-6`) for the error message, so a form column needs no extra margin. In a row, or as the last thing in a card, pass `wrapperClassName="mb-0"`. `className` styles the trigger; width and flex placement go in `wrapperClassName`.

## Examples

Correct:

```tsx
<Select
  id="run-frequency"
  label="Frequency"
  size="small"
  hideLabel
  wrapperClassName="mb-0 w-40"
  value={frequency}
  onValueChange={setFrequency}
  options={[
    { value: "daily", label: "Daily" },
    { value: "weekly", label: "Weekly" },
  ]}
/>
```

Incorrect: a DropdownMenu built to pick a value. It has no selected state, no label and no form semantics.

```tsx wrong
<DropdownMenu>
  <DropdownMenuTrigger asChild>
    <Button variant="secondary">{frequency}</Button>
  </DropdownMenuTrigger>
  <DropdownMenuContent>
    <DropdownMenuItem onSelect={() => setFrequency("daily")}>
      Daily
    </DropdownMenuItem>
  </DropdownMenuContent>
</DropdownMenu>
```

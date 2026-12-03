# Input

Use for a labelled form field: text, email, password (with a show toggle), number, amount, url, date and `type="textarea"`. Use `SearchInput` for a search box, `Select` for picking one option from a list, and `Textarea` for a bare multi-line box with no label or error. Inside a react-hook-form `FormField`, render it under `FormControl` as usual.

## Props that decide the look

- The default `size="medium"` (46px) is the majority, about 90 of 134 call sites: forms in dialogs, settings and auth pages. `size="small"` (36px, about 43 sites) is for a field inside a dense row, a side panel or the builder. Match the fields beside yours; never set a height class.
- `label` and `id` are required. To hide the label visually (a field whose purpose is clear from its row), pass `hideLabel`: the label becomes the `aria-label`. About 35 call sites do.
- `error` shows a red message under the field and turns the border red. `hint` shows grey text beside the label. `labelTooltip` adds an info icon with help text.
- `bare` renders only the `<input>` or `<textarea>` with no label, wrapper or error line (4 call sites, for fields set inside a bar that draws its own box). It also skips the IME keydown guard, so its `onKeyDown` must use `isKey`.

## The error slot and rows

The field always reserves room under itself for the error message (`mb-6`, 24px), so the layout does not jump when an error appears. In a form column that spacing is the gap between fields: do not add your own margin.

When the field sits in a row with a button, or is the last thing in a card, remove that space with `wrapperClassName="mb-0"`. Call sites also write `!mb-0`; `cn()` already lets `mb-0` replace `mb-6`, so the `!` is not needed. Width and flex placement go in `wrapperClassName` too (`flex-1`, `w-full`), not in `className`, which styles the control itself.

## Examples

Correct:

```tsx
<div className="flex items-end gap-2">
  <Input
    id="invite-email"
    label="Email"
    type="email"
    size="small"
    hideLabel
    wrapperClassName="mb-0 flex-1"
    value={email}
    error={emailError}
    onChange={(e) => setEmail(e.target.value)}
  />
  <Button size="small">Invite</Button>
</div>
```

Incorrect: a raw `<input>` styled by hand, with no label, error slot or focus style.

```tsx wrong
<input
  className="text-sm h-9 rounded-md border px-3"
  placeholder="Email"
  value={email}
  onChange={(e) => setEmail(e.target.value)}
/>
```

Incorrect: the reserved error space is fought with a negative margin on the control instead of `wrapperClassName`.

```tsx wrong
<Input id="invite-email" label="Email" className="-mb-6" />
```

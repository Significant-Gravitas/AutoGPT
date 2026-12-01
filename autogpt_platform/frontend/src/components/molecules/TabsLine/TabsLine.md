# TabsLine

Use for tabs that show one panel at a time: a page's or a sheet's sections that the person switches between. Use `ScrollableTabs` when every section stays on the page and a tab scrolls to it, `Select` when the choice is a form value, and `MultiToggle` for filters that each turn on or off.

## Variant

Set the variant once on `TabsLine`; the list, triggers and panels read it.

```
Is it a two-way switch shaped like a segmented control?
 └── Yes → variant="pill"
Is it on the team pages, or a sheet or dialog that opens from them?
 └── Yes → variant="compact"
Otherwise (library, billing settings, admin tables, integration dialogs)
 └── no variant: the default purple underline
```

- The default (10 of 15 call sites) is an underline in the brand purple with 14px medium labels.
- `variant="compact"` (4 sites: the expert profile, Otto's page, the skill sheet, the add-skill dialog) is the same underline in a neutral colour, with tighter triggers and the first tab flush left.
- `variant="pill"` (1 site, the wallet's one-time top-up or auto-refill switch) puts the triggers in a grey rounded track and raises the active one. Its list is 320px wide (`w-80`) unless you set a width in `className`.
- `TabsLineTrigger` takes `icon` (a Hugeicon, drawn at 14px before the label). `TabsLineList` takes `flush` to align the first tab with the edge.

Each `TabsLineTrigger value` needs a `TabsLineContent` with the same `value`. Control it with `value` and `onValueChange`, or let it run with `defaultValue`.

## Examples

Correct:

```tsx
<TabsLine variant="compact" defaultValue="overview">
  <TabsLineList>
    <TabsLineTrigger value="overview">Overview</TabsLineTrigger>
    <TabsLineTrigger value="runs">Runs</TabsLineTrigger>
  </TabsLineList>
  <TabsLineContent value="overview">{overview}</TabsLineContent>
  <TabsLineContent value="runs">{runs}</TabsLineContent>
</TabsLine>
```

Incorrect: tabs rebuilt from buttons, with no keyboard arrows, no tab roles and the active state painted by hand.

```tsx wrong
<div className="flex border-b">
  <Button
    variant="ghost"
    className={tab === "runs" ? "text-brand" : ""}
    onClick={() => setTab("runs")}
  >
    Runs
  </Button>
</div>
```

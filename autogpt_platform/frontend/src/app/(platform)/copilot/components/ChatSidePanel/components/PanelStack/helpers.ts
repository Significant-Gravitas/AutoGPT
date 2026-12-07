/** Whether an Escape press belongs to the panel's drill-in stack: focus is
 *  in the panel (or nowhere, after the clicked row went away), and not in a
 *  field the person has typed into. A menu or dialog keeps its own Escape:
 *  its focus sits outside the panel. */
export function isEscapeForStack(
  panel: Element | null,
  focused: Element | null,
): boolean {
  if (!panel) return false;
  const isNowhere = !focused || focused === document.body;
  if (!isNowhere && !panel.contains(focused)) return false;
  if (
    (focused instanceof HTMLInputElement ||
      focused instanceof HTMLTextAreaElement) &&
    focused.value !== ""
  )
    return false;
  return true;
}

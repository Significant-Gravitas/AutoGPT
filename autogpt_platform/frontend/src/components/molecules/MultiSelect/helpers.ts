/** Whether a row stays in a `field` while something is typed. */
export function matchesText(text: string, typed: string) {
  return text.toLocaleLowerCase().includes(typed.trim().toLocaleLowerCase());
}

/** A caller's handler first, then the field's own, which it can't switch off. */
export function callBoth<Args extends unknown[]>(
  theirs: ((...args: Args) => void) | undefined,
  own: (...args: Args) => void,
) {
  return (...args: Args) => {
    theirs?.(...args);
    own(...args);
  };
}

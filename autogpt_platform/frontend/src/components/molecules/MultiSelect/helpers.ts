/** Whether a row stays in a `field` while something is typed. */
export function matchesText(text: string, typed: string) {
  return text.toLocaleLowerCase().includes(typed.trim().toLocaleLowerCase());
}

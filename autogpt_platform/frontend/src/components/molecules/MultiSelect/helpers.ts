/** The `field` variant's filter for cmdk: rows whose text holds what is typed
 *  stay, in the order they were given. The value is an id and isn't searched. */
export function matchText(_id: string, typed: string, text: string[] = []) {
  const wanted = typed.trim().toLocaleLowerCase();
  return text.join(" ").toLocaleLowerCase().includes(wanted) ? 1 : 0;
}

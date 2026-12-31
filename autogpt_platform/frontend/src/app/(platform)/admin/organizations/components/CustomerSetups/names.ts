// A longer name stays whole where the setup is described, and gives way to a
// plain word in a title or a button.
const LONGEST_IN_TITLE = 30;
const LONGEST_IN_BUTTON = 24;

export function nameInTitle(name: string | null) {
  return name && name.length <= LONGEST_IN_TITLE ? name : "this customer";
}

export function fitsButton(name: string) {
  return name.length <= LONGEST_IN_BUTTON;
}

export function possessive(name: string) {
  return name.endsWith("s") ? `${name}'` : `${name}'s`;
}

/** "Birch", "Birch and Cedar", or "Birch and 2 others". */
export function joinNames([first, ...rest]: string[]) {
  if (rest.length === 0) return first;
  return `${first} and ${rest.length === 1 ? rest[0] : `${rest.length} others`}`;
}

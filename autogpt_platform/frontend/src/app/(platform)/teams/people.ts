interface Named {
  name?: string | null;
  email: string;
}

export function personName(person: Named) {
  return person.name?.trim() || person.email;
}

/** What a sentence calls them: "Nadia", or the email of someone without a
 *  name. */
export function firstName(person: Named) {
  return person.name?.trim().split(/\s+/)[0] || person.email;
}

export function initialsOf(person: Named) {
  const words = personName(person).split(/\s+/);
  const picked = words.length > 1 ? [words[0], words[words.length - 1]] : words;
  // By code point: half an emoji renders as a broken character.
  return picked.map((word) => [...word][0]?.toUpperCase() ?? "").join("");
}

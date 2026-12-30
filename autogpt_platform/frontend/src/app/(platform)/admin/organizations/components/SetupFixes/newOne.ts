/** Under "A new one", by how many they own already, if that is known. */
export function describeNewOne(owned?: number) {
  return owned === 2
    ? "They keep both, and get a third."
    : "They keep what they have, and get another.";
}

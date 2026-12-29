/** Under "A new one", by how many of theirs have no plan. */
export function describeNewOne(count: number) {
  if (count === 1) return "They keep the one they made, and get a second.";
  return count === 2
    ? "They keep both, and get a third."
    : "They keep those they made, and get another.";
}

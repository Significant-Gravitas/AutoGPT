/**
 * English singular/plural helper (`count === 1` -> singular; all other counts -> plural).
 */
export function pluralize(
  count: number,
  singular: string,
  plural = `${singular}s`,
): string {
  return count === 1 ? singular : plural;
}

/**
 * Formats a localized count followed by the matching singular or plural noun.
 */
export function formatCount(
  count: number,
  singular: string,
  plural?: string,
): string {
  return `${count.toLocaleString()} ${pluralize(count, singular, plural)}`;
}

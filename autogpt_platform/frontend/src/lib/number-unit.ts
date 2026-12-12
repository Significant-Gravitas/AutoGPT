/** "$1,200", "40%", "12 kg": a currency sign goes first, any other sign last. */
export function withUnit(text: string, unit: string | null | undefined) {
  if (!unit) return text;
  if (unit.length === 1 && /\p{Sc}/u.test(unit)) return `${unit}${text}`;
  if (unit.length === 1 && !/[\p{L}\p{N}]/u.test(unit)) return `${text}${unit}`;
  return `${text} ${unit}`;
}

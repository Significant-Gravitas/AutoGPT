import { z } from "zod";

// The backend's limit too (MAX_DESCRIPTION_LENGTH). It has the last word: it
// counts the text as it keeps it, where a ligature like "ﬃ" is three letters.
const MAX_LENGTH = 2000;

export const companyAboutSchema = z
  .string()
  .trim()
  .refine(
    (text) => lengthOf(text) <= MAX_LENGTH,
    "Must be 2,000 characters or less",
  );

export function countCharacters(text: string) {
  const [used, limit] = [lengthOf(text), MAX_LENGTH].map((count) =>
    count.toLocaleString("en-US"),
  );
  return `${used} / ${limit}`;
}

// As the backend counts, by code points: most emojis are one there and two in
// a string's length, which a textarea's maxLength goes by.
function lengthOf(text: string) {
  return Array.from(text).length;
}

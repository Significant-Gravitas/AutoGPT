// The backend's limit too (MAX_DESCRIPTION_LENGTH).
export const COMPANY_ABOUT_MAX_LENGTH = 2000;

export function countCharacters(text: string) {
  const [used, limit] = [text.length, COMPANY_ABOUT_MAX_LENGTH].map((count) =>
    count.toLocaleString("en-US"),
  );
  return `${used} / ${limit}`;
}

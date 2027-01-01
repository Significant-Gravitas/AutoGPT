type ValidationDetailItem = { msg?: unknown };

/** The reason in the body of our server's answer: a sentence, a list of what
 *  didn't fit, or a message with a hint. Null where there is none to read. */
export function readErrorDetail(value: unknown): string | null {
  if (typeof value !== "object" || value === null) return null;
  const detail = (value as { detail?: unknown }).detail;

  if (typeof detail === "string" && detail.length > 0) return detail;

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item: ValidationDetailItem) =>
        typeof item?.msg === "string" ? item.msg : null,
      )
      .filter((msg): msg is string => msg !== null);
    if (messages.length > 0) return messages.join(", ");
  }

  if (typeof detail === "object" && detail !== null) {
    const message = (detail as { message?: unknown }).message;
    if (typeof message === "string" && message.length > 0) {
      const hint = (detail as { hint?: unknown }).hint;
      return typeof hint === "string" && hint.length > 0
        ? `${message} ${hint}`
        : message;
    }
  }

  return null;
}

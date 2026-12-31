export interface AmountSentence {
  before: string;
  after: string;
  // The whole sentence as it is sent, with the amount written in.
  text: string;
}

export interface Message {
  to: string;
  subject: string;
  // An empty string is a blank line the sender fills in.
  paragraphs: (string | AmountSentence)[];
}

export const BLANK_LINE = "";

export function isAmountSentence(
  paragraph: string | AmountSentence,
): paragraph is AmountSentence {
  return typeof paragraph !== "string";
}

export function messageText({ paragraphs }: Message) {
  return paragraphs
    .map((paragraph) =>
      isAmountSentence(paragraph) ? paragraph.text : paragraph,
    )
    .join("\n\n");
}

export function mailURL(message: Message) {
  const to = encodeURIComponent(message.to).replaceAll("%40", "@");
  const subject = encodeURIComponent(message.subject);
  const body = encodeURIComponent(
    messageText(message).replaceAll("\n", "\r\n"),
  );
  return `mailto:${to}?subject=${subject}&body=${body}`;
}

export function firstName(name: string | null | undefined) {
  const trimmed = name?.trim() ?? "";
  return trimmed.split(/\s+/)[0];
}

// Empty where somebody has none: the server gives their address in its place.
// They are then spoken of by their role wherever the address can be reached,
// and greeted without it.
export function nameOnRecord(name: string | null | undefined) {
  const first = firstName(name);
  return first.includes("@") ? "" : first;
}

export function signOff(name: string) {
  return name ? `Thanks,\n${name}` : "Thanks,";
}

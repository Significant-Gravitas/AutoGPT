"use client";

interface Props {
  text: string;
}

// An interview's words as typed: line breaks kept, nothing else read into
// them. The size and colour are the message's own, so the person's words
// stay readable on their bubble.
export function InterviewPlainText({ text }: Props) {
  return <p className="break-words whitespace-pre-wrap">{text}</p>;
}

"use client";

interface Props {
  text: string;
}

// An interview's words as typed: line breaks kept, nothing else read into
// them.
export function InterviewPlainText({ text }: Props) {
  return (
    <p className="text-body break-words whitespace-pre-wrap text-foreground-body">
      {text}
    </p>
  );
}

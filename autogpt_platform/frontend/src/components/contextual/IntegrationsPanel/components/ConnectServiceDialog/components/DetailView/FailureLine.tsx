interface Props {
  /** Nothing is shown without one. */
  line: string | null;
}

/** What went wrong, in the panel itself: a message would lie over its button
 *  on a phone. */
export function FailureLine({ line }: Props) {
  if (!line) return null;
  return (
    <div
      role="alert"
      aria-live="polite"
      className="rounded-lg border border-error/20 bg-error-surface px-3 py-2 text-body text-error-foreground"
    >
      {line}
    </div>
  );
}

import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";

interface Props {
  icon: ReactNode;
  title: string;
  isWaiting: boolean;
  /** What is said under the title. */
  children: ReactNode;
  actions: ReactNode;
  /** For screen readers, as it changes. */
  announcement?: string;
}

/** One thing an expert needs, over the tabs of its page. */
export function AttentionCardFrame({
  icon,
  title,
  isWaiting,
  children,
  actions,
  announcement,
}: Props) {
  return (
    <article className="flex flex-col gap-3 rounded-2xl bg-surface px-3.5 py-2.5 smooth-shadow-ring-sm sm:flex-row sm:items-center">
      <div className="flex min-w-0 flex-1 items-center gap-2.5">
        {icon}
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="flex flex-wrap items-center gap-2">
            <Text
              variant="body"
              weight="medium"
              as="span"
              tone="emphasis"
              className="break-words"
            >
              {title}
            </Text>
            {isWaiting ? (
              <span className="rounded bg-warning-surface px-1.5 py-px font-sans text-caption font-medium text-warning-foreground ring-1 ring-warning-foreground/10 ring-inset">
                Waiting
              </span>
            ) : null}
          </div>
          {children}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5 self-end sm:self-center">
        {actions}
      </div>
      {announcement === undefined ? null : (
        <span className="sr-only" aria-live="polite">
          {announcement}
        </span>
      )}
    </article>
  );
}

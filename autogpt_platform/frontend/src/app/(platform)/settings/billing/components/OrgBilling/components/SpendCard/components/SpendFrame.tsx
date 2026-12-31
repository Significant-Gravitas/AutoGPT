import type { ReactNode } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { formatCents } from "@/lib/money";

interface Props {
  id?: string;
  title: string;
  // What couldn't be loaded, without anybody's name: error reports carry it.
  errorContext: string;
  // Null while the days are being read.
  line: string | null;
  daysButton: ReactNode;
  isError: boolean;
  onRetry: () => void;
  // In place of the rows.
  message?: string | null;
  children: ReactNode;
}

export function SpendFrame({
  id,
  title,
  errorContext,
  line,
  daysButton,
  isError,
  onRetry,
  message,
  children,
}: Props) {
  if (isError)
    return (
      <section
        id={id}
        tabIndex={-1}
        aria-label={title}
        className="scroll-mt-4 focus:outline-none"
      >
        <ErrorCard context={errorContext} onRetry={onRetry} />
      </section>
    );
  return (
    <section
      id={id}
      tabIndex={-1}
      aria-label={title}
      className="flex scroll-mt-4 flex-col overflow-hidden rounded-2xl border border-border-base bg-surface focus:outline-none"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 px-5 pt-4 pb-3 sm:px-6">
        <div className="flex min-w-0 flex-col">
          <Text variant="body" weight="medium" as="h2">
            {title}
          </Text>
          {line === null ? (
            <Skeleton className="h-4 w-56" />
          ) : (
            <Text variant="small" tone="secondary">
              {line}
            </Text>
          )}
        </div>
        {daysButton}
      </div>
      {line === null ? (
        <div className="border-t border-separator p-5">
          <Skeleton className="h-40 w-full" />
        </div>
      ) : message ? (
        <div className="border-t border-separator px-5 py-4 sm:px-6">
          <Text variant="body" tone="secondary">
            {message}
          </Text>
        </div>
      ) : (
        <ul className="flex flex-col divide-y divide-separator border-t border-separator">
          {children}
        </ul>
      )}
    </section>
  );
}

export function TotalRow({ label, cents }: { label: string; cents: number }) {
  return (
    <li className="flex items-center justify-between gap-3 bg-surface-muted px-5 py-3 sm:px-6">
      <Text variant="body" tone="secondary" as="span" className="truncate">
        {label}
      </Text>
      <Text
        variant="body"
        weight="medium"
        tone="primary"
        as="span"
        tabular
        className="shrink-0 md:mr-7"
      >
        {formatCents(cents)}
      </Text>
    </li>
  );
}

export function NothingUsedCard({
  id,
  title,
  message,
}: {
  id?: string;
  title: string;
  message: string;
}) {
  return (
    <section
      id={id}
      tabIndex={-1}
      aria-label={title}
      className="flex scroll-mt-4 flex-col gap-1 rounded-2xl border border-border-base bg-surface px-5 py-4 focus:outline-none sm:px-6"
    >
      <Text variant="body" weight="medium" as="h2">
        {title}
      </Text>
      <Text variant="body" tone="secondary">
        {message}
      </Text>
    </section>
  );
}

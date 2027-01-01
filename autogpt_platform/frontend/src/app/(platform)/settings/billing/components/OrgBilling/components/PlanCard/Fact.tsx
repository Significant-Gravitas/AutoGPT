import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  label: string;
  value: string;
  line?: string | null;
  isLoading?: boolean;
  // Asks again for a number that couldn't be read; the rest of the card stays.
  onRetry?: () => void;
  // What the retry reads again, where it isn't the label.
  subject?: string;
  isWide?: boolean;
  // Goes to the card the number comes from.
  onOpen?: () => void;
  children?: ReactNode;
}

export function Fact({
  label,
  value,
  line,
  isLoading = false,
  onRetry,
  subject = label.toLowerCase(),
  isWide = false,
  onOpen,
  children,
}: Props) {
  return (
    <div
      className={
        isWide
          ? "col-span-2 flex min-w-0 flex-col items-start gap-0.5 sm:col-span-1"
          : "flex min-w-0 flex-col items-start gap-0.5"
      }
    >
      <Text variant="small" tone="muted" as="dt">
        {label}
      </Text>
      {isLoading ? (
        <dd className="flex w-full flex-col gap-1.5" aria-busy>
          <Skeleton className="h-5 w-24" />
          <Skeleton className="h-4 w-28" />
        </dd>
      ) : onRetry ? (
        <>
          <Text variant="body" weight="medium" as="dd">
            Couldn&apos;t load
          </Text>
          <Button
            variant="link"
            size="inline-xs"
            aria-label={`Try again: ${subject}`}
            onClick={onRetry}
          >
            Try again
          </Button>
        </>
      ) : (
        <>
          <Text variant="body" weight="medium" as="dd" tabular>
            {onOpen ? (
              <Button
                variant="link-quiet"
                size="inline"
                aria-label={`${value}, see where it went`}
                onClick={onOpen}
              >
                {value}
              </Button>
            ) : (
              value
            )}
          </Text>
          {line ? (
            <Text variant="small" tone="secondary" as="dd">
              {line}
            </Text>
          ) : null}
          {children}
        </>
      )}
    </div>
  );
}

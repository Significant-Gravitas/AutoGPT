import type { ReactNode } from "react";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { cn } from "@/lib/utils";

interface Props {
  provider: string;
  /** What is missing of the service, in place of the service's name. */
  name?: string;
  /** Beside the name: "Quinn needs it", "Missing". Null where neither is
   *  known. */
  mark: string | null;
  isNeeded?: boolean;
  sentence: string;
  /** What to do about it, where there is nothing to press. */
  more?: string | null;
  /** Its button stands beside the text where there is room. */
  isWide?: boolean;
  children?: ReactNode;
}

/** A service that is needed and that nobody has connected yet. */
export function MissingService({
  provider,
  name = serviceLabelFromIcon(provider),
  mark,
  isNeeded = true,
  sentence,
  more,
  isWide = false,
  children,
}: Props) {
  return (
    <section
      aria-label={name}
      className={cn(
        "flex flex-col gap-3 rounded-2xl border border-dashed border-border-strong p-3",
        isWide && "sm:flex-row sm:flex-wrap sm:items-center",
      )}
    >
      <div
        className={cn("flex items-center gap-3", isWide && "min-w-0 sm:flex-1")}
      >
        <span
          aria-hidden
          className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-separator bg-surface"
        >
          <IntegrationLogo provider={provider} size={20} />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <span className="flex min-w-0 flex-wrap items-center gap-x-2">
            <Text as="span" variant="body" weight="medium" tone="primary">
              {name}
            </Text>
            {mark ? (
              <Badge variant={isNeeded ? "warning" : "info"} size="small">
                {mark}
              </Badge>
            ) : null}
          </span>
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className="break-words"
          >
            {sentence}
          </Text>
        </span>
      </div>
      {more ? (
        <Text variant="small" tone="secondary">
          {more}
        </Text>
      ) : null}
      {children}
    </section>
  );
}

import type { ReactNode } from "react";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";

interface Props {
  provider: string;
  expertName: string;
  sentence: string;
  children?: ReactNode;
}

/** A service an expert's workflows need, that nobody has connected yet. */
export function MissingService({
  provider,
  expertName,
  sentence,
  children,
}: Props) {
  const name = serviceLabelFromIcon(provider);
  return (
    <section
      aria-label={name}
      className="flex flex-col gap-3 rounded-2xl border border-dashed border-border-strong p-3"
    >
      <div className="flex items-center gap-3">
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
            <Badge variant="warning" size="small">
              {expertName} needs it
            </Badge>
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
      {children}
    </section>
  );
}

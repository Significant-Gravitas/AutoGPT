import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";

interface Props {
  // Whose connections are missing.
  name: string;
  sentence: string;
  children?: ReactNode;
}

export function NothingConnected({ name, sentence, children }: Props) {
  return (
    <div className="flex flex-col items-center gap-4 rounded-2xl border border-border-base bg-surface px-6 py-8 text-center">
      <div aria-hidden className="flex items-end">
        <span className="-mr-2 flex size-9 -rotate-12 items-center justify-center rounded-lg border border-border-base bg-surface shadow-sm">
          <IntegrationLogo provider="slack" size={18} />
        </span>
        <span className="z-raised mb-1 flex size-11 items-center justify-center rounded-lg border border-border-base bg-surface shadow-md">
          <IntegrationLogo provider="google" size={22} />
        </span>
        <span className="-ml-2 flex size-9 rotate-12 items-center justify-center rounded-lg border border-border-base bg-surface shadow-sm">
          <IntegrationLogo provider="notion" size={18} />
        </span>
      </div>
      <div className="flex max-w-80 flex-col gap-1">
        <Text variant="body-md" as="h3" weight="medium" className="break-words">
          {name} has nothing connected yet
        </Text>
        <Text variant="body" tone="secondary">
          {sentence}
        </Text>
      </div>
      {children}
    </div>
  );
}

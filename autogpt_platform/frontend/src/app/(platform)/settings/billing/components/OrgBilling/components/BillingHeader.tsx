import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { PlanContact } from "../../PlanContact/PlanContact";

interface Props {
  // Null until it is known who is looking.
  sentence: string | null;
  isPlanCardShown: boolean;
}

export function BillingHeader({ sentence, isPlanCardShown }: Props) {
  return (
    <header className="flex items-start justify-between gap-4 max-md:flex-col max-md:gap-3">
      <div className="flex min-w-0 flex-col gap-1">
        <Text variant="h4" as="h1">
          Billing
        </Text>
        {sentence === null ? (
          <Skeleton className="h-5 w-72 max-w-full" />
        ) : (
          <Text variant="body" tone="secondary" className="break-words">
            {sentence}
          </Text>
        )}
      </div>
      <PlanContact isPlanCardShown={isPlanCardShown} />
    </header>
  );
}

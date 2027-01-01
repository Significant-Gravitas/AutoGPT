import { Badge } from "@/components/atoms/Badge/Badge";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { PlanContact } from "../../PlanContact/PlanContact";
import type { PlanView } from "./PlanCard/plan-words";

interface Props {
  sentence: string | null;
  // Until it is known who is looking.
  isSentenceLoading: boolean;
  badge: PlanView["badge"];
  isPlanCardShown: boolean;
}

export function BillingHeader({
  sentence,
  isSentenceLoading,
  badge,
  isPlanCardShown,
}: Props) {
  return (
    <header className="flex items-start justify-between gap-4 max-md:flex-col max-md:gap-3">
      <div className="flex min-w-0 flex-col gap-1">
        <div className="flex flex-wrap items-center gap-2">
          <Text variant="h4" as="h1">
            Billing
          </Text>
          {badge ? (
            <Badge variant={badge.variant} size="small">
              {badge.label}
            </Badge>
          ) : null}
        </div>
        {isSentenceLoading ? (
          <Skeleton className="h-5 w-72 max-w-full" />
        ) : sentence ? (
          <Text variant="body" tone="secondary" className="break-words">
            {sentence}
          </Text>
        ) : null}
      </div>
      <PlanContact isPlanCardShown={isPlanCardShown} />
    </header>
  );
}

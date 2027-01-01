import type { ReactNode } from "react";

import type { PlanView } from "./PlanCard/plan-words";
import { BillingHeader } from "./BillingHeader";

interface Props {
  // Null where the page's first card says it.
  sentence: string | null;
  isSentenceLoading?: boolean;
  badge?: PlanView["badge"];
  isPlanCardShown?: boolean;
  children: ReactNode;
}

export function BillingPage({
  sentence,
  isSentenceLoading = false,
  badge = null,
  isPlanCardShown = true,
  children,
}: Props) {
  return (
    <div className="mx-auto flex w-full max-w-[900px] flex-col gap-5 pb-8 sm:px-6">
      <BillingHeader
        sentence={sentence}
        isSentenceLoading={isSentenceLoading}
        badge={badge}
        isPlanCardShown={isPlanCardShown}
      />
      {children}
    </div>
  );
}

import type { WaitingPlanTerms } from "@/app/api/__generated__/models/waitingPlanTerms";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { planFacts } from "../helpers";

interface Props {
  /** Null when it couldn't be read. */
  terms: WaitingPlanTerms | null;
  /** What they were shown before the plan changed. */
  before?: WaitingPlanTerms | null;
  isLoading: boolean;
  /** The page and the paywall also say what credits come with it. The dialog
   * does so only when they changed: above its button an amount would read as a
   * price. */
  hasCredits?: boolean;
}

/** What AutoGPT set up, before the person names their organization. */
export function PlanFacts({
  terms,
  before,
  isLoading,
  hasCredits = false,
}: Props) {
  const { user } = useAuth();
  if (isLoading) return <LoadingFacts />;
  if (!terms) {
    return (
      <Text variant="body" tone="secondary">
        The plan and seats are set up. You&apos;ll be the owner, and you can
        invite your team right away.
      </Text>
    );
  }
  return (
    <dl className="divide-y divide-separator rounded-xl bg-surface-muted px-4">
      {planFacts(terms, hasCredits, before).map(({ name, value, was }) => (
        <div
          key={name}
          className="flex items-baseline justify-between gap-4 py-2.5"
        >
          <Text variant="body" as="dt" tone="secondary">
            {name}
          </Text>
          <Text
            variant="body"
            as="dd"
            weight="medium"
            tone="primary"
            className="min-w-0 text-right"
          >
            {value}
            {was ? (
              <Text variant="small" as="span" tone="muted">
                {` · was ${was}`}
              </Text>
            ) : null}
          </Text>
        </div>
      ))}
      <div className="flex items-center justify-between gap-4 py-2.5">
        <Text variant="body" as="dt" tone="secondary">
          Owner
        </Text>
        <dd className="flex items-center gap-2">
          <Avatar className="size-5">
            <AvatarFallback size={20}>
              {user?.user_metadata.name ?? user?.email}
            </AvatarFallback>
          </Avatar>
          <Text variant="body" as="span" weight="medium" tone="primary">
            You
          </Text>
        </dd>
      </div>
    </dl>
  );
}

function LoadingFacts() {
  return (
    <div
      role="status"
      aria-label="Loading your plan"
      className="flex flex-col divide-y divide-separator rounded-xl bg-surface-muted px-4"
    >
      <div className="py-3.5">
        <Skeleton className="h-3.5 w-full" />
      </div>
      <div className="py-3.5">
        <Skeleton className="h-3.5 w-3/4" />
      </div>
      <div className="py-3.5">
        <Skeleton className="h-3.5 w-5/6" />
      </div>
    </div>
  );
}

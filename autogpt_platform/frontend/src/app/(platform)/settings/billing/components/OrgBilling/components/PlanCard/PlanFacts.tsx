import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";

import { showCard, SPEND_CARD_ID } from "../../helpers";
import { Fact } from "./Fact";
import { StoppedAndKept } from "./StoppedAndKept";
import { usePlanFacts } from "./usePlanFacts";

interface Props {
  plan: OrgPlanResponse;
  orgName: string;
}

// What only those who look after the plan see of it.
export function PlanFacts({ plan, orgName }: Props) {
  const {
    memberCount,
    seats,
    lastDay,
    canSeeBalance,
    balanceShownTo,
    credits,
    usedThisMonth,
  } = usePlanFacts(plan);

  if (plan.state === "none")
    return (
      <dl className="border-t border-separator pt-4">
        <Fact {...seats} />
      </dl>
    );

  const showsMoney = canSeeBalance || credits.isLoading;
  return (
    <>
      <dl
        className={`grid grid-cols-2 gap-x-8 gap-y-4 border-t border-separator pt-4 ${showsMoney ? "sm:grid-cols-4" : "sm:grid-cols-3"}`}
      >
        <Fact {...seats}>
          <Link
            href="/settings/organization?tab=members"
            variant="secondary"
            className="mt-1"
          >
            <Text variant="small" as="span">
              See members
            </Text>
          </Link>
        </Fact>
        {lastDay ? <Fact label="Last day" {...lastDay} /> : null}
        {showsMoney ? (
          <>
            <Fact label="Credits left" {...credits} />
            <Fact
              label="Used this month"
              subject="this month's use"
              {...usedThisMonth}
              onOpen={() => showCard(SPEND_CARD_ID)}
            />
          </>
        ) : balanceShownTo ? (
          <Fact
            label="Credits left"
            value={`Shown to ${balanceShownTo}`}
            line={`Only ${orgName}'s owner and billing managers see the balance. You see where it went, below.`}
            isWide
          />
        ) : null}
      </dl>
      {plan.state === "ended" ? (
        <StoppedAndKept memberCount={memberCount} />
      ) : null}
    </>
  );
}

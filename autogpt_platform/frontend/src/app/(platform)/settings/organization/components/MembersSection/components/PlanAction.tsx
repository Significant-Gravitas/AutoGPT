import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { theOwner } from "@/components/contextual/PlanContact/message";

import { ASK_ABOUT_PLAN_URL } from "../plan";

interface Props {
  plan: OrgPlanResponse;
  ownerName: string | null;
  // Set for a member, who asks the owner instead of AutoGPT.
  askOwnerHref: string | null;
}

export function PlanAction({ plan, ownerName, askOwnerHref }: Props) {
  if (askOwnerHref)
    return (
      <Button
        as="NextLink"
        href={askOwnerHref}
        size="small"
        leadingIcon={Mail01Icon}
        className="w-full lg:w-fit"
      >
        {plan.state === "ended"
          ? `Ask ${theOwner(ownerName)} to renew`
          : `Ask ${theOwner(ownerName)}`}
      </Button>
    );
  return (
    <div className="flex flex-col gap-2 lg:flex-row lg:items-center lg:gap-4">
      <Button
        as="NextLink"
        href={ASK_ABOUT_PLAN_URL}
        size="small"
        leadingIcon={Mail01Icon}
        className="w-full lg:w-fit"
      >
        {plan.state === "ended"
          ? "Email AutoGPT to renew"
          : "Email AutoGPT to start a new one"}
      </Button>
      <Text variant="small" tone="secondary">
        Opens already written, to sales@agpt.co.
      </Text>
    </div>
  );
}

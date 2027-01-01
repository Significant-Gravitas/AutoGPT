import {
  ArrowRight01Icon,
  Coins01Icon,
  RepeatIcon,
  UserEdit01Icon,
} from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { flagsToRole, getRole } from "../../../../roleAccess";
import { firstName, personName, wordsFor } from "../../helpers";
import { hasBilling } from "../../plan";
import { useOrgBalance } from "../../useOrgBalance";
import { IconRow } from "../IconRow";
import { PreviousOwnerCredits } from "./PreviousOwnerCredits";

interface Props {
  org: OrgResponse;
  currentMember: OrgMemberResponse;
  // Undefined once they have left the organization.
  previousOwner: OrgMemberResponse | undefined;
  plan: OrgPlanResponse | undefined;
  onDone: () => void;
}

// What somebody sees the first time they come back as the owner.
export function NewOwnerCard({
  org,
  currentMember,
  previousOwner,
  plan,
  onDone,
}: Props) {
  const isCounted = hasBilling(plan);
  const balance = useOrgBalance({ orgId: org.id, isEnabled: isCounted });
  const previousName = previousOwner && firstName(previousOwner);

  return (
    <section
      aria-label={`You own ${org.name} now`}
      className="flex flex-col gap-2 rounded-2xl border border-border-base bg-surface p-4 shadow-sm"
    >
      <div className="flex items-center gap-3">
        <span aria-hidden className="flex shrink-0">
          {previousOwner ? (
            <Avatar className="-mr-2 size-8">
              <AvatarFallback size={32}>
                {personName(previousOwner)}
              </AvatarFallback>
            </Avatar>
          ) : null}
          <Avatar className="size-8">
            <AvatarFallback size={32}>
              {personName(currentMember)}
            </AvatarFallback>
          </Avatar>
        </span>
        <div className="flex min-w-0 flex-1 flex-col">
          <Text variant="body" as="h2" weight="medium">
            You own {org.name} now
          </Text>
          <Text variant="small" tone="secondary">
            {previousOwner
              ? `${previousName} owned it when you were last here, and is ${getRole(flagsToRole(previousOwner)).withArticle} now.`
              : "Somebody else owned it when you were last here."}
          </Text>
        </div>
      </div>
      <ul className="flex flex-col divide-y divide-separator">
        <IconRow
          icon={UserEdit01Icon}
          title="Only you can change roles or remove an admin"
        />
        {isCounted ? (
          <IconRow
            icon={Coins01Icon}
            title={`You can see ${org.name}'s credits`}
            detail={balance ? `${balance} left` : undefined}
          >
            <Button
              as="NextLink"
              href="/settings/billing"
              variant="link-quiet"
              size="inline"
              rightIcon={<Icon icon={ArrowRight01Icon} size={16} />}
            >
              Billing
            </Button>
          </IconRow>
        ) : null}
        <IconRow
          icon={RepeatIcon}
          title={`Only you can hand ${org.name} over${previousOwner ? `, or back to ${wordsFor(previousOwner).them}` : ""}`}
        />
        {isCounted && previousOwner ? (
          <PreviousOwnerCredits orgId={org.id} member={previousOwner} />
        ) : null}
      </ul>
      <div>
        <Button variant="secondary" size="small" onClick={onDone}>
          Got it
        </Button>
      </div>
    </section>
  );
}

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  CreditCardIcon,
  Settings01Icon,
  UserAdd01Icon,
} from "@hugeicons/core-free-icons";
import { fitsOnButton } from "../helpers";
import type { useOrganizationFacts } from "../useOrganizationFacts";

interface Props {
  facts: ReturnType<typeof useOrganizationFacts>;
  /** The organization's. */
  name: string;
}

/** The way into the open organization's settings, and what the person's role
 *  adds: beside it where both fit whole, else under it. */
export function OrganizationButtons({ facts, name }: Props) {
  const { isRoleLoading, canInvite, isInviteOff, canManageBilling } = facts;

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button
        as="NextLink"
        href="/settings/organization?tab=members"
        variant="secondary"
        size="small"
        leadingIcon={Settings01Icon}
        className={cn(
          "max-w-full min-w-fit flex-1",
          isInviteOff && "basis-full",
        )}
      >
        {fitsOnButton(name) ? (
          // Wide letters can still be too much: then the name is cut.
          <span className="flex min-w-0 whitespace-pre">
            <span className="truncate">{name}</span> settings
          </span>
        ) : (
          "Organization settings"
        )}
      </Button>
      {isRoleLoading ? (
        <Skeleton className="h-9 min-w-[8.25rem] flex-1 rounded-pill" />
      ) : null}
      {canInvite && !isInviteOff ? (
        <Button
          as="NextLink"
          href="/settings/organization?tab=invitations"
          variant="secondary"
          size="small"
          leadingIcon={UserAdd01Icon}
          className="min-w-fit flex-1"
        >
          Invite people
        </Button>
      ) : null}
      {isInviteOff ? (
        <div className="grid flex-1 grid-cols-2 items-center gap-2">
          <Button
            variant="secondary"
            size="small"
            leadingIcon={UserAdd01Icon}
            disabled
          >
            Invite people
          </Button>
          <Text variant="small" tone="secondary" className="mx-1">
            Needs a plan
          </Text>
        </div>
      ) : null}
      {canManageBilling ? (
        <Button
          as="NextLink"
          href="/settings/billing"
          variant="secondary"
          size="small"
          leadingIcon={CreditCardIcon}
          className="min-w-fit flex-1"
        >
          Billing
        </Button>
      ) : null}
    </div>
  );
}

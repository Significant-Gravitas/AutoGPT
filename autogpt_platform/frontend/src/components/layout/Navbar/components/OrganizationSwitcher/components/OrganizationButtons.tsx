import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import {
  CreditCardIcon,
  Settings01Icon,
  UserAdd01Icon,
} from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import type { useOrganizationFacts } from "../useOrganizationFacts";

interface Props {
  facts: ReturnType<typeof useOrganizationFacts>;
  /** The first button's words. */
  children: ReactNode;
}

/** The way into the open organization's settings, and what the person's role
 *  adds beside it. */
export function OrganizationButtons({ facts, children }: Props) {
  const { isRoleLoading, canInvite, isInviteOff, canManageBilling } = facts;
  const hasOneButton = !isRoleLoading && !canInvite && !canManageBilling;

  return (
    <div className="grid grid-cols-[minmax(0,1.1fr)_minmax(8.25rem,1fr)] items-center gap-2">
      <Button
        as="NextLink"
        href="/settings/organization?tab=members"
        variant="secondary"
        size="small"
        leadingIcon={Settings01Icon}
        className={cn(
          "min-w-0 [&>svg]:shrink-0",
          (hasOneButton || isInviteOff) && "col-span-2",
        )}
      >
        {children}
      </Button>
      {isRoleLoading ? <Skeleton className="h-9 rounded-pill" /> : null}
      {canInvite && !isInviteOff ? (
        <Button
          as="NextLink"
          href="/settings/organization?tab=invitations"
          variant="secondary"
          size="small"
          leadingIcon={UserAdd01Icon}
        >
          Invite people
        </Button>
      ) : null}
      {isInviteOff ? (
        <>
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
        </>
      ) : null}
      {canManageBilling ? (
        <Button
          as="NextLink"
          href="/settings/billing"
          variant="secondary"
          size="small"
          leadingIcon={CreditCardIcon}
        >
          Billing
        </Button>
      ) : null}
    </div>
  );
}

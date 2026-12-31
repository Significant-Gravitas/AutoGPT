"use client";

import { Alert02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import {
  firstName,
  memberRoleLabel,
  memberRowId,
  nameOnButton,
  personName,
} from "../../helpers";
import { hasBilling } from "../../plan";
import { useOrgBalance } from "../../useOrgBalance";
import { HANDED_OVER_CARD_ID } from "../HandedOverCard";
import { Outcomes } from "../Outcomes";
import { ReturnFocusTo } from "../ReturnFocusTo";
import { handoverOutcomes } from "./helpers";
import { useHandoverDialog } from "./useHandoverDialog";

interface Props {
  org: OrgResponse;
  member: OrgMemberResponse;
  owner: OrgMemberResponse;
  plan: OrgPlanResponse | undefined;
  isOpen: boolean;
  onClose: () => void;
  onHandedOver: () => void;
}

export function HandoverDialog({
  org,
  member,
  owner,
  plan,
  isOpen,
  onClose,
  onHandedOver,
}: Props) {
  const { state, handOver, check } = useHandoverDialog({
    org,
    member,
    onHandedOver,
  });
  const isHandingOver = state === "busy";
  const isDone = state === "done";
  const isUnknown = state === "unknown";
  // As it was before: once it is handed over, the server no longer tells.
  const [isBillingManager] = useState(owner.is_billing_manager);
  const balance = useOrgBalance({
    orgId: org.id,
    isEnabled: isOpen && hasBilling(plan) && !isBillingManager && !isDone,
  });
  const name = firstName(member);

  return (
    <Dialog
      title={
        <span className="block pr-10 [overflow-wrap:anywhere]">
          Make {name} the owner of {org.name}?
        </span>
      }
      styling={{ maxWidth: "35rem" }}
      forceOpen={isOpen && isHandingOver}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open && !isHandingOver) onClose();
        },
      }}
    >
      <Dialog.Content>
        <ReturnFocusTo
          elementId={isDone ? HANDED_OVER_CARD_ID : memberRowId(member)}
          isElsewhere={isDone}
        />
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-3 rounded-xl bg-surface-muted p-3">
            <Avatar className="size-10">
              <AvatarFallback size={40}>{personName(member)}</AvatarFallback>
            </Avatar>
            <div className="flex min-w-0 flex-1 flex-col">
              <Text variant="body" weight="medium" className="truncate">
                {personName(member)}
              </Text>
              <Text variant="small" tone="muted" className="truncate">
                {member.email} · {memberRoleLabel(member)}
              </Text>
            </div>
            <Button
              variant="ghost"
              size="small"
              disabled={isHandingOver}
              onClick={onClose}
            >
              Change
            </Button>
          </div>
          <Outcomes
            outcomes={handoverOutcomes({
              name,
              orgName: org.name,
              credits: hasBilling(plan)
                ? { balance, isKept: isBillingManager }
                : null,
            })}
          />
          {isUnknown || state === "unchanged" ? (
            <Text
              variant="small"
              tone="error-strong"
              role="alert"
              className="flex items-center gap-2"
            >
              <Icon icon={Alert02Icon} size={16} />
              {isUnknown
                ? `We don't know whether ${org.name} was handed over.`
                : `We couldn't hand ${org.name} over. Nothing has changed.`}
            </Text>
          ) : (
            <Text variant="small" tone="muted">
              It happens at once. {name} isn&apos;t asked, and gets no email
              from us. You can send a note next.
            </Text>
          )}
        </div>
        <div className="flex flex-col gap-2 pt-6 lg:flex-row-reverse">
          <Button
            loading={isHandingOver}
            onClick={isUnknown ? check : handOver}
          >
            {isUnknown
              ? "Check again"
              : state === "unchanged"
                ? "Try again"
                : `Make ${nameOnButton(member)} the owner`}
          </Button>
          <Button
            variant="secondary"
            disabled={isHandingOver}
            onClick={onClose}
          >
            {isUnknown ? "Close" : "Stay the owner"}
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}

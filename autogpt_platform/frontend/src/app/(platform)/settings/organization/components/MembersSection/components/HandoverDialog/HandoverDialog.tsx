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
  personName,
  wordsFor,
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
  const hasFailed = isUnknown || state === "unchanged";
  // As it was before: once it is handed over, the server no longer tells.
  const [isBillingManager] = useState(owner.is_billing_manager);
  const balance = useOrgBalance({
    orgId: org.id,
    isEnabled: isOpen && hasBilling(plan) && !isBillingManager && !isDone,
  });
  const { They, them, verb } = wordsFor(member);

  return (
    <Dialog
      title={
        <span className="block pr-10 leading-snug [overflow-wrap:anywhere]">
          Make {firstName(member)} the owner of {org.name}?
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
              <Text
                variant="body"
                weight="medium"
                className="[overflow-wrap:anywhere]"
              >
                {personName(member)}
              </Text>
              <Text variant="small" tone="muted" className="truncate">
                {member.name?.trim() ? `${member.email} · ` : null}
                {memberRoleLabel(member)}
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
              member,
              orgName: org.name,
              credits: hasBilling(plan)
                ? { balance, isKept: isBillingManager }
                : null,
            })}
          />
          {hasFailed ? null : (
            <Text variant="small" tone="muted">
              It happens at once. {They} {verb("isn't", "aren't")} asked, and{" "}
              {verb("gets", "get")} no email from us. You can send a note next.
            </Text>
          )}
        </div>
        {/* On a phone the list is longer than the screen. */}
        <div className="sticky bottom-0 flex flex-col gap-3 bg-surface pt-4 lg:static lg:gap-6 lg:pt-6">
          {hasFailed ? (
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
          ) : null}
          <div className="flex flex-col gap-2 lg:flex-row-reverse">
            <Button
              loading={isHandingOver}
              onClick={isUnknown ? check : handOver}
            >
              {isUnknown
                ? "Check again"
                : state === "unchanged"
                  ? "Try again"
                  : `Make ${them} the owner`}
            </Button>
            <Button
              variant="secondary"
              disabled={isHandingOver}
              onClick={onClose}
            >
              {isUnknown ? "Close" : "Stay the owner"}
            </Button>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}

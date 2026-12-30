"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { isCanceled } from "../../../plan";
import { getRenewedEnd } from "../../PlanDialogs/helpers";
import { useOrganizationSwitch } from "../../TurnOffDialog/useOrganizationSwitch";
import type { CustomerJob } from "./CustomerDialogs";

interface Props {
  org: OrgPlanSummary;
  onJob: (job: CustomerJob) => void;
  onSetUp: (email: string) => void;
}

export function CustomerActions({ org, onJob, onSetUp }: Props) {
  const { plan, owner_email: ownerEmail } = org;
  const toggle = useOrganizationSwitch(org);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-2">
        {!plan && ownerEmail ? (
          <Button size="small" onClick={() => onSetUp(ownerEmail)}>
            Set up their plan
          </Button>
        ) : null}
        {getRenewedEnd(plan) ? (
          <Button size="small" onClick={() => onJob("renew")}>
            Renew
          </Button>
        ) : null}
        {plan ? (
          <Button
            variant="secondary"
            size="small"
            onClick={() => onJob("change-plan")}
          >
            {isCanceled(plan) ? "Start the plan again" : "Change plan"}
          </Button>
        ) : null}
        {plan ? (
          <Button
            variant="secondary"
            size="small"
            onClick={() => onJob("add-credits")}
          >
            Add credits
          </Button>
        ) : null}
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="secondary"
              size="small"
              loading={toggle.isSending}
              rightIcon={<Icon icon={ArrowDown01Icon} size={16} aria-hidden />}
            >
              More
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" collisionPadding={16}>
            {org.access_enabled ? (
              <DropdownMenuItem onSelect={() => onJob("turn-off")}>
                Turn organizations off…
              </DropdownMenuItem>
            ) : (
              <DropdownMenuItem onSelect={() => toggle.turn(true)}>
                Turn organizations on
              </DropdownMenuItem>
            )}
            {plan ? null : (
              <DropdownMenuItem onSelect={() => onJob("change-plan")}>
                Set only a plan…
              </DropdownMenuItem>
            )}
            {plan ? (
              <DropdownMenuItem onSelect={() => onJob("take-back")}>
                Take back this setup…
              </DropdownMenuItem>
            ) : null}
            {plan && !isCanceled(plan) ? (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  tone="danger"
                  onSelect={() => onJob("cancel-plan")}
                >
                  Cancel this plan…
                </DropdownMenuItem>
              </>
            ) : null}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
      {toggle.error ? (
        <Text variant="small" tone="error" className="break-words">
          {toggle.error}
        </Text>
      ) : null}
    </div>
  );
}

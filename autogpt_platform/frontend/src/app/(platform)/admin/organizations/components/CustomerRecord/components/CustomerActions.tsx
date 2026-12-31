"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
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
import type { CustomerJob } from "./CustomerDialogs";

interface Props {
  org: OrgPlanSummary;
  isTurning: boolean;
  onTurnOn: () => void;
  onJob: (job: CustomerJob) => void;
  onSetUp: (email: string) => void;
}

export function CustomerActions({
  org,
  isTurning,
  onTurnOn,
  onJob,
  onSetUp,
}: Props) {
  const { plan, owner_email: ownerEmail } = org;

  return (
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
            loading={isTurning}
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
            <DropdownMenuItem onSelect={onTurnOn}>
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
              {org.from_setup
                ? "Take back this setup…"
                : "Take back this plan…"}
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
  );
}

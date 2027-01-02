import {
  getGetExpertQueryKey,
  getListExpertsQueryKey,
  useUpdateTeamExpertBudget,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { useUpdateExpertBudget } from "@/services/experts/scoped-mutations";
import { Expert } from "@/app/api/__generated__/models/expert";
import type { TeamExpertBudgetUpdate } from "@/app/api/__generated__/models/teamExpertBudgetUpdate";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { toast } from "@/components/molecules/Toast/use-toast";
import { CREDITS_PER_USD, parseUsdToCredits } from "@/lib/credits";
import { useQueryClient } from "@tanstack/react-query";
import { FormEvent, useState } from "react";
import { formatResetTime } from "../../../helpers";

export const WEEKLY_BUDGET_MAX_CREDITS = 1_000_000;

/** An expert's limits, a team's or the person's own. */
export type BudgetedExpert = Pick<
  Expert,
  | "id"
  | "name"
  | "weekly_budget"
  | "daily_budget"
  | "five_hour_budget"
  | "five_hour_resets_at"
> & {
  /** A team's only. 0 never asks. */
  approval_threshold?: number;
};

/** The team that owns the expert. */
export interface BudgetTeam {
  orgID: string;
  teamID: string;
}

interface Args {
  expert: BudgetedExpert;
  team?: BudgetTeam;
  open: boolean;
  onClose: () => void;
}

function toUsdInput(credits: number | null | undefined) {
  if (credits == null) return "";
  const dollars = credits / CREDITS_PER_USD;
  return Number.isInteger(dollars) ? String(dollars) : dollars.toFixed(2);
}

// An empty box means "not set"; anything else must be a dollar amount.
function parseField(value: string) {
  const trimmed = value.trim();
  const credits = trimmed
    ? parseUsdToCredits(trimmed, WEEKLY_BUDGET_MAX_CREDITS)
    : null;
  return { credits, isInvalid: trimmed.length > 0 && credits === null };
}

// Which boxes the owner typed in since the dialog opened.
const NOTHING_EDITED = {
  weekly: false,
  daily: false,
  fiveHour: false,
  approval: false,
};

export function useEditBudgetDialog({ expert, team, open, onClose }: Args) {
  const queryClient = useQueryClient();
  const [value, setValueState] = useState(() =>
    toUsdInput(expert.weekly_budget),
  );
  const [dailyValue, setDailyState] = useState(() =>
    toUsdInput(expert.daily_budget),
  );
  const [fiveHourValue, setFiveHourState] = useState(() =>
    toUsdInput(expert.five_hour_budget),
  );
  const [approvalValue, setApprovalState] = useState(() =>
    toUsdInput(expert.approval_threshold),
  );
  // Only the boxes the owner edited are saved. Comparing a draft with the
  // expert can't tell: `expert.weekly_budget` is the budget in effect (a
  // default when none is stored), and a refetch while the dialog is open can
  // bring in a limit another session set, which an untouched draft would
  // then overwrite.
  const [edited, setEdited] = useState(NOTHING_EDITED);
  function setValue(next: string) {
    setEdited((prev) => ({ ...prev, weekly: true }));
    setValueState(next);
  }
  function setDailyValue(next: string) {
    setEdited((prev) => ({ ...prev, daily: true }));
    setDailyState(next);
  }
  function setFiveHourValue(next: string) {
    setEdited((prev) => ({ ...prev, fiveHour: true }));
    setFiveHourState(next);
  }
  function setApprovalValue(next: string) {
    setEdited((prev) => ({ ...prev, approval: true }));
    setApprovalState(next);
  }

  // Copy the saved caps into the drafts only when the dialog opens. A
  // background refetch (a reset, a run finishing) must not wipe what the
  // owner is typing.
  const [wasOpen, setWasOpen] = useState(open);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open) {
      setValueState(toUsdInput(expert.weekly_budget));
      setDailyState(toUsdInput(expert.daily_budget));
      setFiveHourState(toUsdInput(expert.five_hour_budget));
      setApprovalState(toUsdInput(expert.approval_threshold));
      setEdited(NOTHING_EDITED);
    }
  }

  const weekly = parseField(value);
  const daily = parseField(dailyValue);
  const fiveHour = parseField(fiveHourValue);
  const approval = parseField(approvalValue);
  const isInvalid =
    weekly.isInvalid ||
    daily.isInvalid ||
    fiveHour.isInvalid ||
    approval.isInvalid;

  const saving = {
    mutation: {
      onSuccess: () => {
        if (team) {
          void invalidateTeamExpert(queryClient, {
            id: expert.id,
            organization_id: team.orgID,
            team_id: team.teamID,
          });
        }
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        });
        queryClient.invalidateQueries({ queryKey: getListExpertsQueryKey() });
        toast({ title: "Budget updated" });
        onClose();
      },
      onError: () => {
        toast({
          title: "Could not update the budget",
          description: "Please try again.",
          variant: "destructive" as const,
        });
      },
    },
  };
  const own = useUpdateExpertBudget(saving);
  const teams = useUpdateTeamExpertBudget({
    ...saving,
    request: getTenantRequestInit(team?.orgID, null),
  });
  const isPending = own.isPending || teams.isPending;

  function save(event: FormEvent) {
    event.preventDefault();
    if (isInvalid || isPending) return;
    // Send only the caps the owner edited, so saving one never rewrites
    // the others.
    const data: TeamExpertBudgetUpdate = {};
    if (edited.weekly) data.weekly_budget = weekly.credits;
    if (edited.daily) data.daily_budget = daily.credits;
    if (edited.fiveHour) data.five_hour_budget = fiveHour.credits;
    if (edited.approval) data.approval_threshold = approval.credits;
    if (Object.keys(data).length === 0) {
      onClose();
      return;
    }
    if (team) {
      teams.mutate({
        orgId: team.orgID,
        wsId: team.teamID,
        expertId: expert.id,
        data,
      });
      return;
    }
    own.mutate({ expertId: expert.id, data });
  }

  return {
    value,
    setValue,
    dailyValue,
    setDailyValue,
    fiveHourValue,
    setFiveHourValue,
    approvalValue,
    setApprovalValue,
    weeklyInvalid: weekly.isInvalid,
    dailyInvalid: daily.isInvalid,
    fiveHourInvalid: fiveHour.isInvalid,
    approvalInvalid: approval.isInvalid,
    fiveHourEndsAt: formatResetTime(expert.five_hour_resets_at),
    isInvalid,
    isPending,
    save,
  };
}

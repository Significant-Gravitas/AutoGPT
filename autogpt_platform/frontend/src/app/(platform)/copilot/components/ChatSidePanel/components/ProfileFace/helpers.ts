import type { ReactNode } from "react";
import type { ExpertRun } from "@/app/api/__generated__/models/expertRun";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import type { RunRef } from "../RunDetail/helpers";
import type { ProfileListItem } from "./ProfileListView";

export type ProfileListKind = "schedules" | "workflows" | "skills" | "runs";

/** A view pushed over the profile's root. */
export type ProfileStackView =
  | { kind: ProfileListKind }
  | { kind: "integrations" }
  | { kind: "skill"; name: string }
  | { kind: "workflow"; workflow: ExpertWorkflowRef }
  | { kind: "run"; run: RunRef };

export interface ProfileSkill {
  name: string;
  description?: string | null;
}

/** Everything a profile shows, the same shape for an expert and for Otto. */
export interface ProfileData {
  name: string;
  title: string;
  avatar: ReactNode;
  /** The colour of whoever the profile is about. */
  accentHex: string;
  about?: string | null;
  /** Null for Otto. */
  expertId: string | null;
  schedules: GraphExecutionJobInfo[];
  workflows: ExpertWorkflowRef[];
  skills: ProfileSkill[];
  /** Null where there is no list of runs (Otto has none of his own). */
  runs: ExpertRun[] | null;
  /** How many services the expert can reach; null where integrations are
   *  not one's own (Otto) or the count is not known yet. */
  integrationCount?: number | null;
  /** The lists that failed to load, each with the way to read it again. */
  listErrors?: ProfileListErrors;
}

export type ProfileListErrors = Partial<Record<ProfileListKind, () => unknown>>;

export function getWorkflowName(workflow: ExpertWorkflowRef) {
  return workflow.name || "Untitled workflow";
}

export function getScheduleItems(
  profile: ProfileData,
  push: (view: ProfileStackView) => void,
): ProfileListItem[] {
  return profile.schedules.map((schedule) => {
    // A schedule opens the workflow it runs, when that workflow is one of
    // theirs; the workflow's view shows the schedule too.
    const workflow = profile.workflows.find(
      (item) =>
        item.schedule_id === schedule.id ||
        (!!item.graph_id && item.graph_id === schedule.graph_id),
    );
    return {
      id: schedule.id,
      title: schedule.name,
      detail: safeHumanizeCronExpression(schedule.cron),
      onSelect: workflow
        ? () => push({ kind: "workflow", workflow })
        : undefined,
    };
  });
}

export function getWorkflowItems(
  profile: ProfileData,
  push: (view: ProfileStackView) => void,
): ProfileListItem[] {
  return profile.workflows.map((workflow) => ({
    id: workflow.id,
    title: getWorkflowName(workflow),
    detail: workflow.schedule_cron
      ? safeHumanizeCronExpression(workflow.schedule_cron)
      : workflow.description,
    onSelect: () => push({ kind: "workflow", workflow }),
  }));
}

export function getSkillItems(
  profile: ProfileData,
  push: (view: ProfileStackView) => void,
): ProfileListItem[] {
  return profile.skills.map((skill) => ({
    id: skill.name,
    title: skill.name,
    detail: skill.description,
    onSelect: () => push({ kind: "skill", name: skill.name }),
  }));
}

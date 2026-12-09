"use client";

import {
  AiMagicIcon,
  Calendar03Icon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import { IntegrationsTab } from "../../../ContextPanel/components/IntegrationsTab/IntegrationsTab";
import { PanelViewHeader } from "../PanelStack/PanelViewHeader";
import { RunDetailView } from "../RunDetail/RunDetailView";
import {
  getScheduleItems,
  getSkillItems,
  getWorkflowItems,
  type ProfileData,
  type ProfileStackView,
} from "./helpers";
import { ProfileListView } from "./ProfileListView";
import { ExpertRunsView } from "./views/ExpertRunsView";
import { SkillDetailView } from "./views/SkillDetailView";
import { WorkflowDetailView } from "./views/WorkflowDetailView";

interface Props {
  view: ProfileStackView;
  profile: ProfileData;
  push: (view: ProfileStackView) => void;
  pop: () => void;
}

/** Whichever view is on top of the profile's stack. */
export function ProfileStackPage({ view, profile, push, pop }: Props) {
  const listErrors = profile.listErrors ?? {};
  switch (view.kind) {
    case "schedules":
      return (
        <ProfileListView
          title="Schedules"
          icon={Calendar03Icon}
          items={getScheduleItems(profile, push)}
          onBack={pop}
          onRetry={listErrors.schedules}
        />
      );
    case "workflows":
      return (
        <ProfileListView
          title="Workflows"
          icon={WorkflowSquare01Icon}
          items={getWorkflowItems(profile, push)}
          onBack={pop}
          onRetry={listErrors.workflows}
        />
      );
    case "skills":
      return (
        <ProfileListView
          title="Skills"
          icon={AiMagicIcon}
          items={getSkillItems(profile, push)}
          onBack={pop}
          onRetry={listErrors.skills}
        />
      );
    case "runs":
      return (
        <ExpertRunsView
          runs={profile.runs ?? []}
          onBack={pop}
          onRetry={listErrors.runs}
          onOpenRun={(run) => push({ kind: "run", run })}
        />
      );
    case "integrations":
      return (
        <div className="flex flex-col gap-3 pt-2">
          <PanelViewHeader
            title="Integrations"
            count={profile.integrationCount ?? undefined}
            onBack={pop}
          />
          <IntegrationsTab />
        </div>
      );
    case "skill":
      return (
        <SkillDetailView
          name={view.name}
          expertId={profile.expertId}
          onBack={pop}
        />
      );
    case "workflow":
      return (
        <WorkflowDetailView
          workflow={view.workflow}
          expertId={profile.expertId}
          schedules={profile.schedules}
          onBack={pop}
          onOpenRun={(run) => push({ kind: "run", run })}
        />
      );
    case "run":
      return <RunDetailView run={view.run} onBack={pop} />;
  }
}

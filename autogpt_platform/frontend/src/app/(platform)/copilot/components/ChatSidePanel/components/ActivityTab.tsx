"use client";

import { Clock01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { NEW_SCHEDULED_TASK_PROMPT } from "@/components/contextual/guidedPrompts";
import { useCopilotUIStore } from "../../../store";
import { ActivityArt } from "../../ContextPanel/components/PanelEmptyState/ActivityArt";
import { PanelEmptyState } from "../../ContextPanel/components/PanelEmptyState/PanelEmptyState";
import { SessionActivityCard } from "../../WorkspaceFileCards/components/SessionActivityCard";
import { useSessionActivity } from "../../WorkspaceFileCards/useSessionActivity";

interface Props {
  sessionId: string;
}

/** The runs this chat started and the schedules it created. */
export function ActivityTab({ sessionId }: Props) {
  const { runs, schedules } = useSessionActivity(sessionId);
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);

  if (runs.length === 0 && schedules.length === 0) {
    return (
      <PanelEmptyState
        art={<ActivityArt />}
        title="Nothing running yet"
        description="Workflows Otto runs and tasks it schedules in this chat will show up here."
      >
        <Button
          variant="outline"
          size="small"
          leadingIcon={Clock01Icon}
          onClick={() => setInitialPrompt(NEW_SCHEDULED_TASK_PROMPT)}
        >
          Schedule a task
        </Button>
      </PanelEmptyState>
    );
  }

  return (
    <div className="flex flex-col gap-6">
      <SessionActivityCard sessionId={sessionId} />
    </div>
  );
}

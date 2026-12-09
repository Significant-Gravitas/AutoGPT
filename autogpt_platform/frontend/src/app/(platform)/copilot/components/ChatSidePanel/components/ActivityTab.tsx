"use client";

import { Clock01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { NEW_SCHEDULED_TASK_PROMPT } from "@/components/contextual/guidedPrompts";
import { SlideSwap } from "@/components/molecules/SlideSwap/SlideSwap";
import { useCopilotUIStore } from "../../../store";
import { DeleteFileDialog } from "../../ContextPanel/components/FilesTab/components/DeleteFileDialog";
import { ActivityArt } from "../../ContextPanel/components/PanelEmptyState/ActivityArt";
import { PanelEmptyState } from "../../ContextPanel/components/PanelEmptyState/PanelEmptyState";
import {
  RunsList,
  SchedulesList,
} from "../../WorkspaceFileCards/components/SessionActivityContent";
import { StackSection } from "../../WorkspaceFileCards/components/StackSection";
import { WorkspaceFilesContent } from "../../WorkspaceFileCards/components/WorkspaceFilesContent";
import {
  useSessionActivity,
  useSessionUsage,
} from "../../WorkspaceFileCards/useSessionActivity";
import { useWorkspaceFileCards } from "../../WorkspaceFileCards/useWorkspaceFileCards";
import { SessionFilesView } from "./SessionFilesView";
import { UsageTags } from "./ActivityUsageTags";
import type { PanelStack } from "./PanelStack/usePanelStack";
import type { RunRef } from "./RunDetail/helpers";
import { RunDetailView } from "./RunDetail/RunDetailView";

/** What a row of the Activity tab can open in place. */
export type ActivityView = { kind: "run"; run: RunRef } | { kind: "files" };

interface Props {
  sessionId: string;
  /** Held by the panel, which hides its tabs while a view is open. */
  stack: PanelStack<ActivityView>;
}

/** What this chat did, in one place: what it scheduled, the workflows it
 *  ran, the files it made, and the services and skills it used. A run opens
 *  in place, one step over the list. */
export function ActivityTab({ sessionId, stack }: Props) {
  const { rootRef, viewRef, current, viewKey, direction, push, pop } = stack;

  return (
    <div ref={rootRef}>
      <SlideSwap viewKey={viewKey} direction={direction}>
        <div ref={viewRef} data-view-key={viewKey}>
          {current?.kind === "run" ? (
            <RunDetailView run={current.run} onBack={pop} />
          ) : current?.kind === "files" ? (
            <SessionFilesView
              sessionId={sessionId}
              scope="created"
              onBack={pop}
            />
          ) : (
            <ActivityList
              sessionId={sessionId}
              onOpenRun={(run) => push({ kind: "run", run })}
              onOpenFiles={() => push({ kind: "files" })}
            />
          )}
        </div>
      </SlideSwap>
    </div>
  );
}

interface ListProps {
  sessionId: string;
  onOpenRun: (run: RunRef) => void;
  onOpenFiles: () => void;
}

function ActivityList({ sessionId, onOpenRun, onOpenFiles }: ListProps) {
  const { runs, schedules } = useSessionActivity(sessionId);
  const { providers, skills } = useSessionUsage(sessionId);
  const {
    createdFiles,
    isLoading,
    isError,
    retry,
    isDeleting,
    isZipping,
    pendingDelete,
    setPendingDelete,
    handleOpen,
    handleDownload,
    handleConfirmDelete,
    handleDownloadAll,
  } = useWorkspaceFileCards(sessionId);
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);

  const showFiles = createdFiles.length > 0 || isError;
  const isEmpty =
    runs.length === 0 &&
    schedules.length === 0 &&
    !showFiles &&
    providers.length === 0 &&
    skills.length === 0;

  if (isEmpty) {
    return (
      <PanelEmptyState
        art={<ActivityArt />}
        title="Nothing here yet"
        description="What Otto schedules, runs, creates and uses in this chat will show up here."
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
      {schedules.length > 0 && (
        <StackSection title="Schedules and follow-ups" count={schedules.length}>
          <SchedulesList schedules={schedules} />
        </StackSection>
      )}
      {runs.length > 0 && (
        <StackSection title="Workflows run" count={runs.length}>
          <RunsList
            runs={runs}
            onOpenRun={(run) =>
              onOpenRun({
                executionId: run.executionId,
                graphId: run.graphId,
                libraryAgentId: run.libraryAgentId,
                name: run.name ?? "Workflow run",
              })
            }
          />
        </StackSection>
      )}
      {showFiles && (
        <StackSection
          title="Files created"
          count={isError ? undefined : createdFiles.length}
        >
          <WorkspaceFilesContent
            files={createdFiles}
            isLoading={isLoading}
            isError={isError}
            isZipping={isZipping}
            onOpen={handleOpen}
            onDownload={handleDownload}
            onRequestDelete={setPendingDelete}
            onDownloadAll={handleDownloadAll}
            onRetry={retry}
            onShowAll={onOpenFiles}
            showHeader={false}
            rowStyle="detailed"
          />
        </StackSection>
      )}
      <UsageTags providers={providers} skills={skills} />
      <DeleteFileDialog
        fileName={pendingDelete?.item.name ?? null}
        isDeleting={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => setPendingDelete(null)}
      />
    </div>
  );
}

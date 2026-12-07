"use client";

import { LinkSquare02Icon } from "@hugeicons/core-free-icons";
import { useQueryClient } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { AgentInputsReadOnly } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/AgentInputsReadOnly/AgentInputsReadOnly";
import {
  formatRunDuration,
  isLiveRun,
} from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/RunDetailHeader/helpers";
import { RunFailures } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/SelectedRunView/components/RunFailures/RunFailures";
import { RunOutputs } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/SelectedRunView/components/RunOutputs";
import { useSelectedRunView } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/SelectedRunView/useSelectedRunView";
import { getGetV1GetExecutionDetailsQueryKey } from "@/app/api/__generated__/endpoints/graphs/graphs";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { RunStatusBadge } from "@/components/molecules/RunStatusBadge/RunStatusBadge";
import { useNowSecond } from "@/hooks/useNowSecond";
import { StackSection } from "../../../WorkspaceFileCards/components/StackSection";
import { PanelError } from "../PanelError";
import { formatRunTime, getLibraryRunHref } from "./helpers";
import { RunDetailSkeleton } from "./RunDetailSkeleton";

interface Props {
  graphId: string;
  executionId: string;
  /** Null when the workflow is no longer in the library. */
  agent: LibraryAgent | null;
}

/** The run itself, read the way the library's run page reads it, and kept
 *  fresh while it is still going. */
export function RunDetailBody({ graphId, executionId, agent }: Props) {
  const { run, isLoading, responseError, httpError } = useSelectedRunView(
    graphId,
    executionId,
  );
  const queryClient = useQueryClient();
  // A live run's duration counts up against the clock.
  const nowMs = useNowSecond(isLiveRun(run) && Boolean(run?.started_at));
  const duration = run ? formatRunDuration(run, nowMs) : null;

  if (isLoading && !run) return <RunDetailSkeleton />;
  if (responseError || httpError || !run) {
    return (
      <PanelError
        message="Couldn't load this run."
        onRetry={() =>
          queryClient.refetchQueries({
            queryKey: getGetV1GetExecutionDetailsQueryKey(graphId, executionId),
          })
        }
      />
    );
  }

  const started = formatRunTime(run.started_at);
  const outputs = run.outputs ?? {};
  const hasOutputs = Object.keys(outputs).length > 0;

  return (
    <div className="flex flex-col gap-6">
      <div className="rounded-2xl border border-border-base bg-surface p-1.5">
        <Fact label="Status">
          <RunStatusBadge status={run.status} />
        </Fact>
        <Fact label="Started">{started ?? "Not started yet"}</Fact>
        {duration && <Fact label="Duration">{duration}</Fact>}
      </div>

      {/* The library's alert carries its own side padding; the panel has
          its own, so it is pulled back to the panel's edge. */}
      <div className="-mx-4 empty:hidden">
        <RunFailures run={run} />
      </div>

      <StackSection title="Output">
        {/* The output's copy and download buttons pin to this box's top
            corner, over room kept clear for them. */}
        <div
          className={
            hasOutputs
              ? "relative min-w-0 px-2.5 pt-11 pb-2"
              : "min-w-0 px-2.5 py-2"
          }
        >
          {hasOutputs ? (
            <RunOutputs outputs={outputs} hiddenFromReplay />
          ) : (
            <Text variant="body" tone="muted">
              No output from this run.
            </Text>
          )}
        </div>
      </StackSection>

      {agent && (
        <StackSection title="Input">
          <div className="px-2.5 py-2">
            <AgentInputsReadOnly
              agent={agent}
              inputs={run.inputs}
              credentialInputs={run.credential_inputs}
            />
          </div>
        </StackSection>
      )}

      {agent && (
        <Button
          as="NextLink"
          href={getLibraryRunHref(agent.id, executionId)}
          variant="outline"
          size="small"
          leadingIcon={LinkSquare02Icon}
          className="self-start"
        >
          Open in library
        </Button>
      )}
    </div>
  );
}

interface FactProps {
  label: string;
  children: ReactNode;
}

function Fact({ label, children }: FactProps) {
  return (
    <div className="flex min-h-9 items-center justify-between gap-3 px-2.5 py-1.5">
      <Text as="span" variant="body" tone="muted">
        {label}
      </Text>
      <Text as="span" variant="body" tone="primary" className="text-right">
        {children}
      </Text>
    </div>
  );
}

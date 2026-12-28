"use client";

import {
  LinkSquare01Icon,
  PlayIcon,
  Robot01Icon,
  StarIcon,
  WrenchIcon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";
import { useContext } from "react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { cn } from "@/lib/utils";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { CARD, HALF, RESULT_GRID, StatusPill } from "./ResultCards";
import { asObject, inline, resultItemKey, str } from "./resultHelpers";
import { SubSessionLive, useSubSessionEffectiveStatus } from "./SubSessionLive";
import { useCardExpertTitle } from "./useCardExpertTitle";
import { BackgroundSubtaskStop } from "./BackgroundSubtaskStop";
import { ChatCopyContext } from "../ChatMessagesContainer/ChatCopyContext";
import { openSubWorkLabel, stepCountLabel, subWorkCardName } from "./cardWords";
import { Text } from "@/components/atoms/Text/Text";

function agentHref(
  agent: Record<string, unknown>,
  organizationId: string | null,
  teamId: string | null,
): string | null {
  const id = str(agent, "id");
  if (!id) return null;
  if (str(agent, "source") === "library")
    return getLibraryAgentHref(id, organizationId, teamId);
  const [creator, slug, ...rest] = id.split("/");
  if (!creator || !slug || rest.length > 0) return null;
  return `/marketplace/agent/${encodeURIComponent(creator)}/${encodeURIComponent(slug)}`;
}

interface CardLinkProps {
  href: string;
  label: string;
}

interface AgentListCardProps {
  agents: Record<string, unknown>[];
}

interface OutputCardProps {
  output: Record<string, unknown>;
}

function CardLink({ href, label }: CardLinkProps) {
  return (
    <Link
      href={href}
      aria-label={label}
      className="shrink-0 rounded-pill p-1 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
    >
      <Icon icon={LinkSquare01Icon} size={14} />
    </Link>
  );
}

export function AgentListCard({ agents }: AgentListCardProps) {
  const scope = useCopilotTenantScope();
  return (
    <div className={RESULT_GRID}>
      {agents.map((agent, i) => {
        const href = agentHref(agent, scope.organizationId, scope.teamId);
        const runs = typeof agent.runs === "number" ? agent.runs : null;
        const rating = typeof agent.rating === "number" ? agent.rating : null;
        const subtitle = str(agent, "description");
        return (
          <div
            key={resultItemKey(agent, i)}
            className={CARD + " flex items-start gap-2.5 p-2.5"}
          >
            <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
              <Icon icon={Robot01Icon} size={15} tone="secondary" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <Text
                  variant="body-sm"
                  weight="medium"
                  leading="inherit"
                  tone="emphasis"
                  className="min-w-0 truncate"
                >
                  {str(agent, "name", "agent_name") ?? inline(agent)}
                </Text>
                {str(agent, "creator") && (
                  <span className="shrink-0 truncate text-caption-sm leading-inherit text-foreground-subtle">
                    by {str(agent, "creator")}
                  </span>
                )}
              </div>
              {subtitle && (
                <Text
                  variant="small"
                  leading="4"
                  tone="muted"
                  className="truncate"
                >
                  {subtitle}
                </Text>
              )}
              {(runs !== null || rating !== null) && (
                <div className="mt-1 flex items-center gap-2.5 text-caption-sm leading-inherit text-foreground-subtle">
                  {runs !== null && (
                    <span className="flex items-center gap-1">
                      <Icon icon={PlayIcon} size={10} />
                      {runs.toLocaleString()} runs
                    </span>
                  )}
                  {rating !== null && (
                    <span className="flex items-center gap-1">
                      <Icon icon={StarIcon} size={10} tone="warning-bright" />
                      {rating.toFixed(1)}
                    </span>
                  )}
                </div>
              )}
            </div>
            {href && <CardLink href={href} label="Open workflow" />}
          </div>
        );
      })}
    </div>
  );
}

export function AgentSavedCard({ output }: OutputCardProps) {
  const scope = useCopilotTenantScope();
  const name = str(output, "agent_name", "name", "graph_name") ?? "Workflow";
  const version = output.graph_version;
  const libraryLink =
    str(output, "library_agent_link") ??
    (str(output, "library_agent_id")
      ? getLibraryAgentHref(
          str(output, "library_agent_id") as string,
          scope.organizationId,
          scope.teamId,
        )
      : null);
  const builderLink = str(output, "agent_page_link");
  return (
    <div className={`${CARD} ${HALF} flex items-center gap-2.5 p-2.5`}>
      <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
        <Icon icon={Robot01Icon} size={15} tone="secondary" />
      </div>
      <Text
        variant="body-sm"
        weight="medium"
        leading="inherit"
        tone="emphasis"
        className="min-w-0 flex-1 truncate"
      >
        {name}
      </Text>
      {typeof version === "number" && (
        <span className="shrink-0 rounded-pill bg-surface-hover px-2 py-0.5 text-caption-sm leading-inherit text-foreground-tertiary">
          v{version}
        </span>
      )}
      {builderLink && (
        <Link
          href={builderLink}
          aria-label="Open in builder"
          className="shrink-0 rounded-pill p-1 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
        >
          <Icon icon={WrenchIcon} size={14} />
        </Link>
      )}
      {libraryLink && <CardLink href={libraryLink} label="Open in library" />}
    </div>
  );
}

export function AgentPreviewCard({ output }: OutputCardProps) {
  const { tasksOn } = useContext(ChatCopyContext);
  const name = str(output, "agent_name", "name") ?? "Workflow preview";
  const count =
    typeof output.node_count === "number" ? output.node_count : null;
  return (
    <div className={`${CARD} ${HALF} flex items-center gap-2.5 p-2.5`}>
      <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
        <Icon icon={Robot01Icon} size={15} tone="secondary" />
      </div>
      <div className="min-w-0 flex-1">
        <Text
          variant="body-sm"
          weight="medium"
          leading="inherit"
          tone="emphasis"
          className="truncate"
        >
          {name}
        </Text>
        {str(output, "description", "message") && (
          <Text variant="small" leading="4" tone="muted" className="truncate">
            {str(output, "description", "message")}
          </Text>
        )}
      </div>
      {count !== null && (
        <span className="shrink-0 rounded-pill bg-surface-hover px-2 py-0.5 text-caption-sm leading-inherit text-foreground-tertiary">
          {stepCountLabel(count, tasksOn)}
        </span>
      )}
    </div>
  );
}

interface SubSessionCardProps extends OutputCardProps {
  minimal?: boolean;
  /** A teammate's run (delegated or handed off), not Otto's own part of
   *  the task, so a missing name still reads "Expert". */
  teammate?: boolean;
}

export function SubSessionCard({
  output,
  minimal = false,
  teammate = false,
}: SubSessionCardProps) {
  const { tasksOn } = useContext(ChatCopyContext);
  const frozenStatus = str(output, "status");
  const response = str(output, "response");
  const link = str(output, "sub_autopilot_session_link");
  const subSessionId = str(output, "sub_session_id");
  const background = !!str(output, "background_task_id");
  const status = useSubSessionEffectiveStatus(
    subSessionId,
    frozenStatus,
    background,
  );
  const elapsed =
    typeof output.elapsed_seconds === "number" ? output.elapsed_seconds : null;
  const expert = asObject(output.expert);
  const avatarUrl = expert && str(expert, "avatar_url");
  const roleLabel = useCardExpertTitle(expert);
  const name =
    (expert && str(expert, "name")) ??
    subWorkCardName(background, tasksOn, teammate);
  return (
    <div className={cn(CARD, "w-full rounded-2xl p-2.5")}>
      <div className="flex items-center gap-2.5">
        <ExpertAvatar name={name} avatarUrl={avatarUrl ?? null} size={28} />
        <Text
          variant="body-sm"
          weight="medium"
          leading="inherit"
          tone="emphasis"
          className="min-w-0 flex-1 truncate"
        >
          {name}
          {roleLabel && (
            <span className="ml-1.5 font-normal text-foreground-subtle">
              {roleLabel}
            </span>
          )}
        </Text>
        {elapsed !== null && (
          <span className="shrink-0 text-caption-sm leading-inherit text-foreground-subtle">
            {elapsed >= 60
              ? `${Math.floor(elapsed / 60)}m ${Math.round(elapsed % 60)}s`
              : `${Math.round(elapsed)}s`}
          </span>
        )}
        {status && <StatusPill status={status} />}
        {background &&
          subSessionId &&
          ["running", "queued", "unknown"].includes(status ?? "") && (
            <BackgroundSubtaskStop sessionId={subSessionId} />
          )}
        {link && <CardLink href={link} label={openSubWorkLabel(tasksOn)} />}
      </div>
      {!minimal && response && (
        <p className="mt-1.5 line-clamp-2 pl-9 text-caption text-foreground-tertiary">
          {response}
        </p>
      )}
      {/* Keyed to the FROZEN status on purpose: once mounted for a running
          output, the live view stays up after completion showing the final
          steps + answer (it stops polling on its own). */}
      {!minimal && subSessionId && (
        <SubSessionLive
          subSessionId={subSessionId}
          background={background}
          active={["running", "queued"].includes(
            frozenStatus?.toLowerCase() ?? "",
          )}
        />
      )}
    </div>
  );
}

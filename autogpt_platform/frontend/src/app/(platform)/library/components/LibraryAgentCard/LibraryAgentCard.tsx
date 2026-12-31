"use client";

import { Text } from "@/components/atoms/Text/Text";
import Image from "next/image";
import { stashCopilotPrompt } from "@/services/copilot/prompt-handoff";
import NextLink from "next/link";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";

import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { cn } from "@/lib/utils";
import { AgentCardMenu } from "./components/AgentCardMenu";
import { FavoriteButton } from "./components/FavoriteButton";
import { useImageFallback } from "@/hooks/useImageFallback";
import { isInAPersonsLibrary } from "./helpers";
import { useLibraryAgentCard } from "./useLibraryAgentCard";
import { useFavoriteAnimation } from "../../context/FavoriteAnimationContext";
import { StatusBadge } from "../StatusBadge/StatusBadge";
import { ContextualActionButton } from "../ContextualActionButton/ContextualActionButton";
import type { AgentStatusInfo } from "../../types";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { Chatting01Icon, EyeIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  getCopilotStartHref,
  getLibraryAgentHref,
} from "@/services/org-team/builder";
import { shouldBypassImageOptimization } from "@/lib/utils/image";
import { spring } from "@/components/styles/motion";

const PLACEHOLDER_GRADIENTS = [
  "bg-gradient-to-r from-success/45 to-info/30",
  "bg-gradient-to-r from-pink/45 to-brand/30",
  "bg-gradient-to-r from-warning-border to-orange/45",
  "bg-gradient-to-r from-info/30 to-sky/30",
  "bg-gradient-to-r from-indigo/30 to-brand/30",
];

interface Props {
  agent: LibraryAgent;
  statusInfo: AgentStatusInfo;
  draggable?: boolean;
  /** On a team's own page, that team: a copy starts there. */
  pageTeamId?: string;
}

export function LibraryAgentCard({
  agent,
  statusInfo,
  draggable = true,
  pageTeamId,
}: Props) {
  const { id, name, image_url } = agent;
  const agentHref = getLibraryAgentHref(
    id,
    agent.organization_id ?? null,
    agent.team_id ?? null,
  );
  const { showImage, handleImageError } = useImageFallback(image_url);
  const router = useRouter();
  const { triggerFavoriteAnimation } = useFavoriteAnimation();

  function handleDragStart(e: React.DragEvent<HTMLDivElement>) {
    e.dataTransfer.setData("application/agent-id", id);
    e.dataTransfer.effectAllowed = "move";
  }

  const { isFavorite, handleToggleFavorite } = useLibraryAgentCard({
    agent,
    onFavoriteAdd: triggerFavoriteAnimation,
  });

  const { offReason: chatOffReason } = useChatWork(
    agent.organization_id ?? null,
  );

  const hasError = statusInfo.status === "error";
  // A card is dragged into a folder, so one that can't go in any stays put.
  const isDraggable = draggable && isInAPersonsLibrary(agent);

  const card = (
    <div
      draggable={isDraggable}
      onDragStart={handleDragStart}
      className={
        isDraggable
          ? "[@media(pointer:fine)]:cursor-grab [@media(pointer:fine)]:active:cursor-grabbing"
          : undefined
      }
    >
      <motion.div
        layoutId={`agent-card-${id}`}
        data-testid="library-agent-card"
        data-agent-id={id}
        className={cn(
          "group relative inline-flex h-auto min-h-[10.625rem] w-full max-w-[25rem] flex-col items-start justify-start gap-2.5 rounded-medium border bg-surface will-change-transform hover:shadow-md",
          hasError ? "border-error" : "border-separator",
        )}
        transition={{
          type: "spring",
          ...spring.gentle,
        }}
      >
        <NextLink href={agentHref} className="flex-shrink-0">
          <div
            className={cn(
              "relative flex items-center gap-3 pt-3 pr-4",
              statusInfo.scheduleUnknown ? "pl-4" : "pl-2",
            )}
          >
            {!statusInfo.scheduleUnknown && (
              <StatusBadge status={statusInfo.status} />
            )}
            <Text variant="small" tone="subtle">
              {`${statusInfo.totalRuns} ${statusInfo.totalRuns === 1 ? "task" : "tasks"}`}
            </Text>
          </div>
        </NextLink>
        <FavoriteButton
          isFavorite={isFavorite}
          onClick={handleToggleFavorite}
          className="absolute top-0 right-10"
        />
        <AgentCardMenu agent={agent} pageTeamId={pageTeamId} />

        <div className="flex w-full flex-1 flex-col px-4 pb-2">
          <NextLink
            href={agentHref}
            className="flex w-full items-start justify-between gap-2 hyphens-auto no-underline hover:no-underline focus:ring-0"
          >
            <Text
              variant="h5"
              data-testid="library-agent-card-name"
              className="line-clamp-3 break-words"
            >
              {name}
            </Text>

            {!showImage || !image_url ? (
              <div
                className={`h-[3.64rem] w-[6.70rem] flex-shrink-0 rounded-small [background-size:200%_200%] ${
                  PLACEHOLDER_GRADIENTS[parseInt(id.slice(0, 8), 16) % 5]
                }`}
              />
            ) : (
              <Image
                src={image_url}
                alt={`${name} preview image`}
                width={107}
                height={58}
                unoptimized={shouldBypassImageOptimization(image_url)}
                className="flex-shrink-0 rounded-small object-cover"
                onError={handleImageError}
              />
            )}
          </NextLink>

          <div className="mt-4 flex w-full items-center justify-end gap-1 border-t border-separator pt-2 pb-0">
            <button
              type="button"
              onClick={() => router.push(agentHref)}
              data-testid="library-agent-card-see-runs-link"
              className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-body-sm leading-inherit font-medium whitespace-nowrap text-foreground-secondary transition-colors hover:bg-surface-muted hover:text-foreground-emphasis"
            >
              <Icon icon={EyeIcon} size={14} className="shrink-0" />
              See tasks
            </button>
            <ContextualActionButton
              status={statusInfo.status}
              agentID={id}
              executionID={statusInfo.activeExecutionID ?? undefined}
              organizationID={agent.organization_id ?? null}
              teamID={agent.team_id ?? null}
            />
            <ReadOnlyReasonTooltip reason={chatOffReason}>
              <button
                type="button"
                disabled={chatOffReason !== null}
                onClick={() => {
                  stashCopilotPrompt({
                    prompt: `Tell me about my workflow with library workflow ID ${id}. Use find_library_agent with this exact agent_id to look it up, then summarize its current status, recent runs, and how I can get the most out of it.`,
                    autosubmit: true,
                  });
                  router.push(
                    getCopilotStartHref(
                      agent.organization_id ?? null,
                      agent.team_id ?? null,
                    ),
                  );
                }}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-body-sm leading-inherit font-medium whitespace-nowrap text-foreground-secondary transition-colors hover:bg-surface-muted hover:text-foreground-emphasis disabled:pointer-events-none disabled:opacity-50"
              >
                <Icon icon={Chatting01Icon} size={14} className="shrink-0" />
                Chat
              </button>
            </ReadOnlyReasonTooltip>
          </div>
        </div>
      </motion.div>
    </div>
  );

  if (hasError && statusInfo.lastError) {
    return (
      <Tooltip inheritDelay>
        <TooltipTrigger asChild>{card}</TooltipTrigger>
        <TooltipPortal>
          <TooltipContent
            // oxlint-disable-next-line design-system/no-restyle -- Text has no tone for the dark tooltip (deferred)
            className="max-w-xs text-error-inverse"
          >
            {statusInfo.lastError}
          </TooltipContent>
        </TooltipPortal>
      </Tooltip>
    );
  }

  return card;
}

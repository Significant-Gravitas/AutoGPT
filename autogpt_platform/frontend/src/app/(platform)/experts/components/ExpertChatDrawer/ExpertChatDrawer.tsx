"use client";

import { getExpertRoleLabel } from "@/services/experts/expert-role-label";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { ChatUsageOrganizationContext } from "@/app/(platform)/copilot/ChatUsageOrganizationContext";
import { VoiceOffReasonContext } from "@/app/(platform)/copilot/VoiceOffReasonContext";
import { CopilotTenantScopeProvider } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { getCopilotHref } from "@/services/org-team/builder";
import { ArrowExpandIcon, NoteEditIcon } from "@hugeicons/core-free-icons";
import { useState, type ReactNode } from "react";
import { ExpertSidePanel } from "../ExpertSidePanel/ExpertSidePanel";
import {
  IdentityAvatar,
  PanelIdentity,
} from "../ExpertSidePanel/IdentityAvatar";
import type { ChatTarget } from "./helpers";
import { useDrawerPlan } from "./useDrawerPlan";
import { useExpertChatDrawer } from "./useExpertChatDrawer";

const DEFAULT_CHAT_WIDTH = 480;

interface Props {
  target: ChatTarget | null;
  onClose: () => void;
  resumeLatest?: boolean;
  threadKey?: number;
  /** Sent as the first message of the thread started by `threadKey`. */
  seedPrompt?: string | null;
  /** One line over the chat. */
  notice?: ReactNode;
}

export function ExpertChatDrawer({
  target,
  onClose,
  resumeLatest = true,
  threadKey = 0,
  seedPrompt = null,
  notice,
}: Props) {
  const chat = useExpertChatDrawer({
    target,
    isOpen: target !== null,
    resumeLatest,
    threadKey,
    seedPrompt,
  });
  const plan = useDrawerPlan({
    organizationID: chat.chatScope.organizationId,
    sessionID: chat.sessionId,
    authProvider: chat.sessionAuthProvider,
  });
  const copilotHref = chat.sessionId
    ? getCopilotHref(
        chat.sessionId,
        chat.chatScope.organizationId,
        chat.chatScope.teamId,
      )
    : target?.expertId
      ? `/copilot?expertId=${target.expertId}&new=1`
      : "/copilot";
  const identity = target
    ? {
        name: target.name,
        avatarUrl: target.avatarUrl,
        color: target.color,
        isAutopilot: target.expertId === null,
      }
    : null;

  return (
    <ExpertSidePanel
      identity={identity}
      title={target?.name ?? ""}
      ariaLabel={target ? `Chat with ${target.name}` : ""}
      panelId="chat"
      closeLabel="Close chat panel"
      showIdentity={!!chat.sessionId}
      headerActions={
        <>
          <ReadOnlyReasonTooltip reason={plan.newTaskOffReason}>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              shape="sharp"
              leadingIcon={NoteEditIcon}
              aria-label="New task"
              disabled={!chat.sessionId || plan.newTaskOffReason !== null}
              onClick={chat.startNewThread}
            />
          </ReadOnlyReasonTooltip>
          <Button
            as="NextLink"
            href={copilotHref}
            variant="ghost"
            size="icon-xs"
            shape="sharp"
            leadingIcon={ArrowExpandIcon}
            aria-label="Open in Chat"
          />
        </>
      }
      defaultWidth={DEFAULT_CHAT_WIDTH}
      onClose={onClose}
    >
      {target ? notice : null}
      {identity && target ? (
        <ChatUsageOrganizationContext value={chat.chatScope.organizationId}>
          <CopilotTenantScopeProvider {...chat.chatScope}>
            <ChatPanelBody
              key={threadKey}
              target={target}
              identity={identity}
              chat={chat}
              plan={plan}
            />
          </CopilotTenantScopeProvider>
        </ChatUsageOrganizationContext>
      ) : null}
    </ExpertSidePanel>
  );
}

interface BodyProps {
  target: ChatTarget;
  identity: PanelIdentity;
  chat: ReturnType<typeof useExpertChatDrawer>;
  plan: ReturnType<typeof useDrawerPlan>;
}

function ChatPanelBody({ target, identity, chat, plan }: BodyProps) {
  const {
    sessionId,
    messages,
    status,
    error,
    stop,
    onSend,
    onActionSend,
    queuedMessages,
    isResolvingSession,
    isCreating,
    pendingSend,
  } = chat;

  const isStreaming = status === "streaming" || status === "submitted";
  const [isPlanLineShown, setIsPlanLineShown] = useState(false);

  return (
    <CopilotChatActionsProvider
      onSend={onActionSend}
      onBackendTurn={chat.followBackendTurn}
    >
      <div className="flex min-h-0 flex-1 flex-col">
        {isResolvingSession ? (
          <div className="flex flex-1 items-center justify-center px-4 py-6">
            <Text variant="small" tone="muted">
              Opening chat…
            </Text>
          </div>
        ) : sessionId || pendingSend ? (
          <div className="flex min-h-0 flex-1 flex-col">
            <VoiceOffReasonContext value={plan.voiceOffReason}>
              <ChatMessagesContainer
                messages={messages}
                status={status}
                error={error}
                isLoading={false}
                sessionID={sessionId}
                organizationId={chat.chatScope.organizationId}
                teamId={chat.chatScope.teamId}
                queuedMessages={queuedMessages}
                pendingSend={pendingSend}
                turnStats={chat.turnStats}
                isTurnSettling={chat.isTurnSettling}
                variant="compact"
                showThreadHeader={false}
                hasPlanLine={isPlanLineShown}
              />
            </VoiceOffReasonContext>
          </div>
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 py-6 text-center">
            <IdentityAvatar
              identity={identity}
              className="h-24 w-24"
              imageSize={192}
            />
            <div className="space-y-0.5">
              <Text variant="body" weight="medium" tone="primary">
                What can I do for you?
              </Text>
              <Text variant="small" tone="muted">
                {target.name} · {getExpertRoleLabel(target.role)}
              </Text>
            </div>
          </div>
        )}
        <div className="shrink-0 px-3 pt-2 pb-5">
          <ChatInput
            inputId="expert-chat-input"
            variant="compact"
            onSend={onSend}
            disabled={isResolvingSession || isCreating || plan.isOff}
            stacked={plan.isOff}
            topStrip={
              plan.isOff ? (
                <PlanLine
                  organizationID={chat.chatScope.organizationId}
                  place="chat"
                  isJoined
                  isFrameless
                  onShownChange={setIsPlanLineShown}
                />
              ) : null
            }
            isUploadingFiles={!!pendingSend}
            isStreaming={isStreaming}
            isTurnStarting={status === "submitted"}
            onStop={stop}
            onEnqueue={onSend}
            canAttachWhileStreaming
            placeholder={plan.hint ?? `Message ${target.name}…`}
            uploadOffReason={plan.uploadOffReason}
            hasSession={!!sessionId}
            expertId={target.expertId}
            expertName={target.name}
            assistantName={target.name}
          />
        </div>
      </div>
    </CopilotChatActionsProvider>
  );
}

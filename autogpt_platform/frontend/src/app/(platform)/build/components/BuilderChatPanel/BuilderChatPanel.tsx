"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { ChatUsageOrganizationContext } from "@/app/(platform)/copilot/ChatUsageOrganizationContext";
import { CopilotTenantScopeProvider } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { cn } from "@/lib/utils";
import { useRef } from "react";
import { NoModelNotice } from "./components/NoModelNotice";
import { PanelHeader } from "./components/PanelHeader";
import { useBuilderChatPanel } from "./useBuilderChatPanel";
import { BubbleChatIcon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  className?: string;
}

export function BuilderChatPanel({ className }: Props) {
  const panelRef = useRef<HTMLDivElement>(null);
  const {
    isOpen,
    handleToggle,
    sessionId,
    messages,
    status,
    error,
    stop,
    onSend,
    pendingSend,
    followBackendTurn,
    queuedMessages,
    isTurnSettling,
    isBootstrapping,
    hasNoModel,
    chatPlan,
    revertTargetVersion,
    handleRevert,
    bindError,
    bootstrapError,
    retryBind,
    retryBootstrap,
    tenantScope,
    transportCheckError,
    retryTransportCheck,
  } = useBuilderChatPanel({ panelRef });

  const isStreaming = status === "streaming" || status === "submitted";
  // A chat that was open when the plan stopped stays open to read.
  const toggleOffReason = isOpen || sessionId ? null : chatPlan.offReason;
  const activeError = bindError ?? bootstrapError ?? transportCheckError;
  const activeRetry = bindError
    ? retryBind
    : bootstrapError
      ? retryBootstrap
      : transportCheckError
        ? retryTransportCheck
        : null;
  const activeErrorTitle = bindError
    ? "Could not start the builder chat"
    : bootstrapError
      ? "Could not create a blank workflow"
      : "Could not check the AI connection";

  return (
    <div
      className={cn(
        "pointer-events-none fixed right-4 bottom-4 z-overlay flex flex-col items-end gap-2",
        className,
      )}
    >
      {isOpen && (
        <CopilotChatActionsProvider
          onSend={onSend}
          onBackendTurn={followBackendTurn}
          chatSurface="builder"
        >
          <div
            ref={panelRef}
            role="complementary"
            aria-label="Builder chat panel"
            className="pointer-events-auto flex h-[70vh] max-h-[calc(100vh-6rem)] w-[26rem] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-xl border border-node-border bg-surface shadow-2xl sm:h-[75vh]"
          >
            <PanelHeader
              onClose={handleToggle}
              canRevert={revertTargetVersion != null}
              revertTargetVersion={revertTargetVersion}
              onRevert={handleRevert}
              revertOffReason={chatPlan.offReason}
            />

            <div className="flex h-0 min-h-0 flex-1 flex-col">
              {chatPlan.isOff && !sessionId ? (
                <div className="flex flex-1 items-center justify-center px-4 py-6">
                  <PlanLine organizationID={tenantScope.organizationId} />
                </div>
              ) : hasNoModel ? (
                <NoModelNotice />
              ) : activeError && activeRetry ? (
                <div className="flex flex-1 flex-col px-4 py-6">
                  <Text
                    variant="body"
                    leading="5"
                    tone="secondary"
                    as="div"
                    className="flex flex-1 flex-col items-center justify-center gap-3 text-center"
                  >
                    <Text
                      variant="body"
                      weight="medium"
                      leading="5"
                      tone="body"
                    >
                      {activeErrorTitle}
                    </Text>
                    <Text variant="body" leading="5" tone="muted">
                      Something went wrong. Retry to try again.
                    </Text>
                    <button
                      type="button"
                      onClick={activeRetry}
                      className="rounded-md border border-border-strong bg-surface px-3 py-1.5 text-foreground-body shadow-sm hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand focus-visible:outline-none"
                    >
                      <Text
                        variant="body"
                        weight="medium"
                        leading="5"
                        as="span"
                        tone="inherit"
                      >
                        Retry
                      </Text>
                    </button>
                  </Text>
                </div>
              ) : isBootstrapping ? (
                <div className="flex flex-1 items-center justify-center px-4 py-6">
                  <Text variant="body" leading="5" tone="muted" as="div">
                    Preparing builder chat…
                  </Text>
                </div>
              ) : sessionId ? (
                <ChatUsageOrganizationContext
                  value={tenantScope.organizationId}
                >
                  <CopilotTenantScopeProvider
                    organizationId={tenantScope.organizationId}
                    teamId={tenantScope.teamId}
                  >
                    <div className="flex min-h-0 flex-1 flex-col">
                      <ChatMessagesContainer
                        messages={messages}
                        status={status}
                        error={error}
                        isLoading={false}
                        sessionID={sessionId}
                        organizationId={tenantScope.organizationId}
                        teamId={tenantScope.teamId}
                        queuedMessages={queuedMessages}
                        pendingSend={pendingSend}
                        isTurnSettling={isTurnSettling}
                      />
                    </div>
                    <div className="relative shrink-0 border-t border-separator bg-surface px-3 pt-2 pb-2">
                      <ChatInput
                        inputId="builder-chat-input"
                        onSend={onSend}
                        disabled={chatPlan.isOff}
                        stacked={chatPlan.isOff}
                        topStrip={
                          chatPlan.isOff ? (
                            <PlanLine
                              organizationID={tenantScope.organizationId}
                              place="chat"
                              isJoined
                              isFrameless
                            />
                          ) : null
                        }
                        isUploadingFiles={!!pendingSend}
                        isStreaming={isStreaming}
                        isTurnStarting={status === "submitted"}
                        onStop={stop}
                        onEnqueue={onSend}
                        placeholder={
                          chatPlan.hint ??
                          "Ask the builder to edit or run this workflow…"
                        }
                        hasSession={true}
                        sessionId={sessionId}
                      />
                    </div>
                  </CopilotTenantScopeProvider>
                </ChatUsageOrganizationContext>
              ) : (
                <div className="flex flex-1 items-center justify-center px-4 py-6">
                  <Text variant="body" leading="5" tone="muted" as="div">
                    Open a workflow to start chatting with the builder.
                  </Text>
                </div>
              )}
            </div>
          </div>
        </CopilotChatActionsProvider>
      )}

      <div className="pointer-events-auto">
        <ReadOnlyReasonTooltip reason={toggleOffReason}>
          <button
            type="button"
            onClick={handleToggle}
            disabled={toggleOffReason !== null}
            aria-expanded={isOpen}
            aria-label={isOpen ? "Close chat" : "Chat with builder"}
            className={cn(
              "flex h-12 w-12 items-center justify-center rounded-pill shadow-lg transition-colors",
              "disabled:pointer-events-none disabled:border-separator disabled:bg-surface-muted disabled:text-foreground-disabled",
              "focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 focus-visible:outline-none",
              isOpen
                ? "bg-action text-action-foreground hover:bg-fill-bold"
                : "border border-node-border bg-surface text-foreground-body hover:bg-surface-muted",
            )}
          >
            {isOpen ? (
              <Icon icon={Cancel01Icon} size={20} />
            ) : (
              <Icon icon={BubbleChatIcon} size={22} />
            )}
          </button>
        </ReadOnlyReasonTooltip>
      </div>
    </div>
  );
}

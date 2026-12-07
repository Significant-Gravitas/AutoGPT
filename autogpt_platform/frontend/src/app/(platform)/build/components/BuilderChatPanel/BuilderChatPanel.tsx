"use client";

import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { cn } from "@/lib/utils";
import { Key } from "@/services/storage/local-storage";
import { useRef } from "react";
import { BuilderDock } from "../BuilderDock/BuilderDock";
import { EmptyChatHint } from "./components/EmptyChatHint";
import { NoModelNotice } from "./components/NoModelNotice";
import { PanelHeader } from "./components/PanelHeader";
import { useBuilderChatPanel } from "./useBuilderChatPanel";
import { BubbleChatIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

// 26rem, the width of the floating card this panel used to be.
const DEFAULT_WIDTH = 416;
const MIN_WIDTH = 360;
const MAX_WIDTH = 640;

interface Props {
  className?: string;
}

export function BuilderChatPanel({ className }: Props) {
  const panelRef = useRef<HTMLDivElement>(null);
  const {
    isOpen,
    handleToggle,
    handleClose,
    sessionId,
    messages,
    status,
    error,
    stop,
    onSend,
    queuedMessages,
    isTurnSettling,
    isBootstrapping,
    hasNoModel,
    revertTargetVersion,
    handleRevert,
    bindError,
    bootstrapError,
    retryBind,
    retryBootstrap,
    transportCheckError,
    retryTransportCheck,
  } = useBuilderChatPanel({ panelRef });

  const isStreaming = status === "streaming" || status === "submitted";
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
    <>
      {/* The launcher sits in the canvas corner while the panel is shut;
          once it is open the panel's header closes it. */}
      {!isOpen && (
        <button
          type="button"
          onClick={handleToggle}
          aria-expanded={false}
          aria-label="Chat with builder"
          className={cn(
            "absolute right-4 bottom-4 z-overlay flex h-12 w-12 items-center justify-center rounded-pill border border-node-border bg-surface text-foreground-body shadow-lg transition-colors hover:bg-surface-muted",
            "focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 focus-visible:outline-none",
            className,
          )}
        >
          <Icon icon={BubbleChatIcon} size={22} />
        </button>
      )}
      <BuilderDock
        panel="chat"
        side="right"
        open={isOpen}
        label="Builder chat panel"
        storageKey={Key.BUILDER_CHAT_PANEL_WIDTH}
        defaultWidth={DEFAULT_WIDTH}
        minWidth={MIN_WIDTH}
        maxWidth={MAX_WIDTH}
        onClose={handleClose}
        panelRef={panelRef}
        header={
          <PanelHeader
            onClose={handleToggle}
            canRevert={revertTargetVersion != null}
            revertTargetVersion={revertTargetVersion}
            onRevert={handleRevert}
          />
        }
      >
        <CopilotChatActionsProvider onSend={onSend} chatSurface="builder">
          {hasNoModel ? (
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
                <Text variant="body" weight="medium" leading="5" tone="body">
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
            <>
              <div className="relative flex min-h-0 flex-1 flex-col">
                <ChatMessagesContainer
                  messages={messages}
                  status={status}
                  error={error}
                  isLoading={false}
                  sessionID={sessionId}
                  queuedMessages={queuedMessages}
                  isTurnSettling={isTurnSettling}
                />
                {messages.length === 0 && !isStreaming && <EmptyChatHint />}
              </div>
              <div className="relative shrink-0 border-t border-separator px-3 pt-2 pb-2">
                <ChatInput
                  inputId="builder-chat-input"
                  onSend={onSend}
                  disabled={false}
                  isStreaming={isStreaming}
                  isTurnStarting={status === "submitted"}
                  onStop={stop}
                  onEnqueue={onSend}
                  placeholder="Ask the builder to edit or run this workflow…"
                  hasSession={true}
                />
              </div>
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center px-4 py-6">
              <Text variant="body" leading="5" tone="muted" as="div">
                Open a workflow to start chatting with the builder.
              </Text>
            </div>
          )}
        </CopilotChatActionsProvider>
      </BuilderDock>
    </>
  );
}

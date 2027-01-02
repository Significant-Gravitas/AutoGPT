"use client";

import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { useChatExtras } from "@/app/(platform)/copilot/useChatExtras";
import { CopilotTenantScopeProvider } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { BrainIcon, Cancel01Icon } from "@hugeicons/core-free-icons";

interface Props {
  scopeName: string;
  isOpen: boolean;
  isStarting: boolean;
  startError: boolean;
  sessionId: string | null;
  organizationId: string | null;
  messages: React.ComponentProps<typeof ChatMessagesContainer>["messages"];
  status: React.ComponentProps<typeof ChatMessagesContainer>["status"];
  error: React.ComponentProps<typeof ChatMessagesContainer>["error"];
  queuedMessages: React.ComponentProps<
    typeof ChatMessagesContainer
  >["queuedMessages"];
  isTurnSettling: boolean;
  onSend: React.ComponentProps<typeof ChatInput>["onSend"];
  pendingSend?: React.ComponentProps<
    typeof ChatMessagesContainer
  >["pendingSend"];
  onBackendTurn: () => void;
  onStop: () => void;
  onRetry: () => void;
  onClose: () => void;
}

export function MemoryChatPanel({
  scopeName,
  isOpen,
  isStarting,
  startError,
  sessionId,
  organizationId,
  messages,
  status,
  error,
  queuedMessages,
  isTurnSettling,
  onSend,
  pendingSend,
  onBackendTurn,
  onStop,
  onRetry,
  onClose,
}: Props) {
  const { uploadOffReason } = useChatExtras(organizationId);
  if (!isOpen) return null;

  const isStreaming = status === "streaming" || status === "submitted";

  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-overlay flex flex-col items-end">
      <CopilotChatActionsProvider onSend={onSend} onBackendTurn={onBackendTurn}>
        <div
          role="complementary"
          aria-label="Memory chat panel"
          className="pointer-events-auto flex h-[70vh] max-h-[calc(100vh-6rem)] w-[26rem] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-xl border border-border-base bg-surface shadow-2xl sm:h-[75vh]"
        >
          <div className="flex items-center justify-between border-b border-separator px-4 py-3">
            <div className="flex items-center gap-2 text-brand">
              <Icon icon={BrainIcon} size={18} />
              <span className="text-body font-semibold text-foreground-emphasis">
                {scopeName}&apos;s memory
              </span>
            </div>
            <Button
              variant="ghost"
              size="icon"
              onClick={onClose}
              aria-label="Close memory chat"
            >
              <Icon icon={Cancel01Icon} size={16} />
            </Button>
          </div>

          <div className="flex h-0 min-h-0 flex-1 flex-col">
            {startError ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-3 px-4 py-6 text-center text-body text-foreground-secondary">
                <p className="font-medium text-foreground-emphasis">
                  Could not start the memory chat
                </p>
                <p className="text-foreground-tertiary">
                  Something went wrong. Retry to try again.
                </p>
                <Button variant="secondary" size="small" onClick={onRetry}>
                  Retry
                </Button>
              </div>
            ) : isStarting || !sessionId ? (
              <div className="flex flex-1 items-center justify-center px-4 py-6 text-body text-foreground-tertiary">
                Starting memory chat…
              </div>
            ) : (
              <CopilotTenantScopeProvider
                organizationId={organizationId}
                teamId={null}
              >
                <div className="flex min-h-0 flex-1 flex-col">
                  <ChatMessagesContainer
                    messages={messages}
                    status={status}
                    error={error}
                    isLoading={false}
                    sessionID={sessionId}
                    organizationId={organizationId}
                    teamId={null}
                    queuedMessages={queuedMessages}
                    pendingSend={pendingSend}
                    isTurnSettling={isTurnSettling}
                  />
                </div>
                <div className="relative shrink-0 border-t border-separator bg-surface px-3 pt-2 pb-2">
                  <ChatInput
                    inputId="memory-chat-input"
                    onSend={onSend}
                    disabled={false}
                    isUploadingFiles={!!pendingSend}
                    uploadOffReason={uploadOffReason}
                    isStreaming={isStreaming}
                    isTurnStarting={status === "submitted"}
                    onStop={onStop}
                    onEnqueue={onSend}
                    placeholder="Ask or update…"
                    hasSession={true}
                    sessionId={sessionId}
                  />
                </div>
              </CopilotTenantScopeProvider>
            )}
          </div>
        </div>
      </CopilotChatActionsProvider>
    </div>
  );
}

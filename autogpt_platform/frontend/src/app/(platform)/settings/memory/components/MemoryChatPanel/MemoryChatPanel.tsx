"use client";

import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { ChatMessagesContainer } from "@/app/(platform)/copilot/components/ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { Button } from "@/components/atoms/Button/Button";
import { DockedPanel } from "@/components/layout/RightPanel/DockedPanel";
import { RightPanelHeader } from "@/components/layout/RightPanel/RightPanelHeader";
import { usePersistedPanelWidth } from "@/components/layout/RightPanel/usePersistedPanelWidth";
import { Key } from "@/services/storage/local-storage";
import { BrainIcon } from "@hugeicons/core-free-icons";
import { SettingsPanelSlot } from "../../../components/SettingsPanelSlot/SettingsPanelSlot";

// 26rem, the width of the floating card this panel used to be.
const DEFAULT_WIDTH = 416;
const MIN_WIDTH = 360;
const MAX_WIDTH = 640;
// Kept beside the panel: the settings section menu (237px) and the narrowest
// the settings page still reads well at (480px).
const PAGE_RESERVED_WIDTH = 237 + 480;

interface Props {
  scopeName: string;
  isOpen: boolean;
  isStarting: boolean;
  startError: boolean;
  sessionId: string | null;
  messages: React.ComponentProps<typeof ChatMessagesContainer>["messages"];
  status: React.ComponentProps<typeof ChatMessagesContainer>["status"];
  error: React.ComponentProps<typeof ChatMessagesContainer>["error"];
  queuedMessages: React.ComponentProps<
    typeof ChatMessagesContainer
  >["queuedMessages"];
  isTurnSettling: boolean;
  onSend: (message: string) => Promise<void>;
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
  messages,
  status,
  error,
  queuedMessages,
  isTurnSettling,
  onSend,
  onStop,
  onRetry,
  onClose,
}: Props) {
  const { width, setWidth } = usePersistedPanelWidth({
    storageKey: Key.MEMORY_CHAT_PANEL_WIDTH,
    defaultWidth: DEFAULT_WIDTH,
    minWidth: MIN_WIDTH,
    maxWidth: MAX_WIDTH,
  });
  const isStreaming = status === "streaming" || status === "submitted";

  return (
    <SettingsPanelSlot>
      <DockedPanel
        open={isOpen}
        label="Memory chat panel"
        width={width}
        onWidthChange={setWidth}
        minWidth={MIN_WIDTH}
        maxWidth={MAX_WIDTH}
        reservedWidth={PAGE_RESERVED_WIDTH}
        fitToRow
        onEscape={onClose}
        header={
          <RightPanelHeader
            title={`${scopeName}'s memory`}
            icon={BrainIcon}
            closeLabel="Close memory chat"
            onClose={onClose}
          />
        }
      >
        <CopilotChatActionsProvider onSend={onSend}>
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
            <>
              <div className="flex min-h-0 flex-1 flex-col">
                <ChatMessagesContainer
                  messages={messages}
                  status={status}
                  error={error}
                  isLoading={false}
                  sessionID={sessionId}
                  queuedMessages={queuedMessages}
                  isTurnSettling={isTurnSettling}
                />
              </div>
              <div className="relative shrink-0 border-t border-separator px-3 pt-2 pb-2">
                <ChatInput
                  inputId="memory-chat-input"
                  onSend={onSend}
                  disabled={false}
                  isStreaming={isStreaming}
                  isTurnStarting={status === "submitted"}
                  onStop={onStop}
                  onEnqueue={onSend}
                  placeholder="Ask or update…"
                  hasSession={true}
                />
              </div>
            </>
          )}
        </CopilotChatActionsProvider>
      </DockedPanel>
    </SettingsPanelSlot>
  );
}

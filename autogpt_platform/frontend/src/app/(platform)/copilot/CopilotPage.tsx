"use client";

import { LowCreditBanner } from "@/components/layout/TopUpPrompt/LowCreditBanner/LowCreditBanner";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { cn } from "@/lib/utils";
import dynamic from "next/dynamic";
import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";
import { CopilotChatHost } from "./CopilotChatHost";
import { ChatFrame } from "./components/ChatFrame/ChatFrame";
import { ChatFrameHandoffContext } from "./components/ChatFrame/chatFrameHandoff";
import { useChatFrameHandoff } from "./components/ChatFrame/useChatFrameHandoff";
import { ContextPanelAutoOpen } from "./components/ContextPanel/ContextPanelAutoOpen";
import { CopilotModals } from "./components/CopilotModals/CopilotModals";
import { FileDropZone } from "./components/FileDropZone/FileDropZone";
import { NotificationBanner } from "./components/NotificationBanner/NotificationBanner";
import {
  FLOATING_CONTROLS_BAND_CLASS,
  FLOATING_CONTROLS_BAND_ID,
} from "./helpers/floatingControlsBand";
import { useIsMobile } from "./useIsMobile";

const ArtifactPanel = dynamic(
  () =>
    import("./components/ArtifactPanel/ArtifactPanel").then(
      (m) => m.ArtifactPanel,
    ),
  { ssr: false },
);

const ContextPanel = dynamic(
  () =>
    import("./components/ContextPanel/ContextPanel").then(
      (m) => m.ContextPanel,
    ),
  { ssr: false },
);

export function CopilotPage() {
  const [droppedFiles, setDroppedFiles] = useState<File[]>([]);
  const isMobile = useIsMobile();

  const { isUserLoading, isLoggedIn } = useAuth();
  // Read sessionId here purely to key the chat-host subtree. The view still
  // remounts on session switch, but the underlying AI SDK Chat runtime now
  // lives in a per-session registry so live streams can continue in
  // background JS state while another chat is on screen.
  const [sessionId] = useQueryState("sessionId", parseAsString);
  const [kickoffParam] = useQueryState("kickoff", parseAsString);
  const [expertIdParam] = useQueryState("expertId", parseAsString);

  const isChatReady = !isUserLoading && isLoggedIn;
  const frame = useChatFrameHandoff(isChatReady, sessionId);
  const isFrameShown = frame.isShown || !isChatReady;
  const handoff = {
    isFrameShown,
    takeSnapshot: frame.takeSnapshot,
    reportChatLoaded: frame.reportChatLoaded,
    reportChatWaiting: frame.reportChatWaiting,
  };

  return (
    <SidebarProvider
      defaultOpen={true}
      // The chat column needs an explicit, viewport-bound height: it relies on
      // a definite height so its inner `min-h-0` chain lets the messages area
      // (not the page) absorb growth — e.g. expanding the task progress
      // accordion above the input. The chrome's ancestors (SidebarProvider
      // `min-h-svh` → SidebarInset `flex-1` → `section flex-1`) only set a
      // *minimum* height, so `height: 100%` would resolve to content height
      // and the accordion would push the input below the fold. The inset
      // header overlays the chat (see PlatformChrome) instead of stacking
      // above it, so the full viewport is available. `svh` keeps the input
      // visible when mobile browser chrome is shown.
      className="h-svh min-h-0"
    >
      <ChatFrameHandoffContext value={handoff}>
        {/* The chat loads under the frame, kept out of reach until the frame
            hands it the message box, so typing never lands in a box that is
            about to be replaced. */}
        <div className="relative flex h-full w-full min-w-0">
          {isChatReady && (
            <div
              inert={isFrameShown}
              className={cn(
                "isolate flex h-full w-full min-w-0",
                isFrameShown && "invisible",
              )}
            >
              <MainArea
                isMobile={isMobile}
                sessionId={sessionId}
                droppedFiles={droppedFiles}
                setDroppedFiles={setDroppedFiles}
              />
            </div>
          )}
          {isFrameShown && (
            <ChatFrame
              // A frame per conversation, so what is typed for one never
              // reaches another's composer.
              key={sessionId ?? "new"}
              onUnmount={(snapshot) => frame.keepSnapshot(snapshot, sessionId)}
              restore={() => frame.keptSnapshot(sessionId)}
              onBusyChange={frame.reportFrameBusy}
              hasSession={!!sessionId}
              // An expert's kickoff opens its chat itself and hides the
              // composer meanwhile, so text typed here would have nowhere to go.
              hasComposer={!(kickoffParam === "1" && expertIdParam)}
              className="absolute inset-0 z-raised"
            />
          )}
        </div>
        {isChatReady && (
          <>
            {isMobile && sessionId && (
              <ContextPanel sessionId={sessionId} mobile />
            )}
            {isMobile && <ArtifactPanel mobile />}
            <CopilotModals />
          </>
        )}
      </ChatFrameHandoffContext>
    </SidebarProvider>
  );
}

interface MainAreaProps {
  isMobile: boolean;
  sessionId: string | null;
  droppedFiles: File[];
  setDroppedFiles: (files: File[]) => void;
}

function MainArea({
  isMobile,
  sessionId,
  droppedFiles,
  setDroppedFiles,
}: MainAreaProps) {
  return (
    <div className="flex h-full w-full flex-row overflow-hidden">
      <div className="relative flex min-w-0 flex-1 overflow-hidden bg-canvas">
        <FileDropZone
          className="relative flex min-w-0 flex-1 flex-col overflow-hidden px-0"
          onFilesDropped={setDroppedFiles}
        >
          {/* max-lg:pt-16 clears the floating inset-header controls (sidebar
              toggle + workspace-files trigger) that overlay the top-left
              corner. The chat's plan banner, in the chat host, takes that
              place when this holds nothing (peer). */}
          <div className="peer flex flex-col gap-3 px-4 pt-4 empty:hidden max-lg:pt-16">
            <LowCreditBanner />
            <NotificationBanner />
          </div>
          <CopilotChatHost
            key={`chat-host-${sessionId ?? "new"}`}
            droppedFiles={droppedFiles}
            onDroppedFilesConsumed={() => setDroppedFiles([])}
            floatingControls="newLayout"
          />
          {/* A phone's menu button floats over a new chat's page, which
              scrolls: what scrolls up goes under this band, not under the
              button. An open chat's thread header has its own. */}
          {!sessionId && (
            <div
              aria-hidden
              id={FLOATING_CONTROLS_BAND_ID}
              className={cn(
                "absolute inset-x-0 top-0 z-raised bg-canvas",
                FLOATING_CONTROLS_BAND_CLASS,
              )}
            />
          )}
          {/* Owns the session-entry reset that forgets the previous chat's
              artifact. */}
          <ContextPanelAutoOpen
            key={`context-auto-open-${sessionId ?? "new"}`}
            sessionId={sessionId}
          />
        </FileDropZone>
      </div>
      {!isMobile && sessionId && <ContextPanel sessionId={sessionId} />}
      {!isMobile && sessionId && <ArtifactPanel sessionId={sessionId} />}
    </div>
  );
}

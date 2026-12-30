"use client";

import { LowCreditBanner } from "@/components/layout/TopUpPrompt/LowCreditBanner/LowCreditBanner";
import { InvitationSheet } from "@/components/contextual/InvitationSheet/InvitationSheet";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { cn } from "@/lib/utils";
import dynamic from "next/dynamic";
import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";
import { CopilotChatHost } from "./CopilotChatHost";
import { ContextPanelAutoOpen } from "./components/ContextPanel/ContextPanelAutoOpen";
import { CopilotModals } from "./components/CopilotModals/CopilotModals";
import { FileDropZone } from "./components/FileDropZone/FileDropZone";
import { HomeNotices } from "./components/HomeNotices/HomeNotices";
import { NotificationBanner } from "./components/NotificationBanner/NotificationBanner";
import { ScaleLoader } from "./components/ScaleLoader/ScaleLoader";
import {
  FLOATING_CONTROLS_BAND_CLASS,
  FLOATING_CONTROLS_BAND_ID,
} from "./helpers/floatingControlsBand";
import { useIsMobile } from "./useIsMobile";
import { useMayBeRoutineRun } from "./useMayBeRoutineRun";
import { RoutineRunMedia } from "@/providers/known-pictures/known-pictures";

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
  const mayBeRoutineRun = useMayBeRoutineRun(sessionId);

  if (isUserLoading || !isLoggedIn) {
    return (
      <div className="fixed inset-0 z-overlay flex items-center justify-center bg-canvas">
        <ScaleLoader className="text-foreground-subtle" />
      </div>
    );
  }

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
      <MainArea
        isMobile={isMobile}
        sessionId={sessionId}
        droppedFiles={droppedFiles}
        setDroppedFiles={setDroppedFiles}
      />
      <RoutineRunMedia isRun={mayBeRoutineRun}>
        {isMobile && sessionId && <ContextPanel sessionId={sessionId} mobile />}
        {isMobile && <ArtifactPanel key={sessionId} mobile />}
      </RoutineRunMedia>

      <CopilotModals />
      <InvitationSheet />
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
  const mayBeRoutineRun = useMayBeRoutineRun(sessionId);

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
            {sessionId ? <NotificationBanner /> : <HomeNotices />}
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
      <RoutineRunMedia isRun={mayBeRoutineRun}>
        {!isMobile && sessionId && <ContextPanel sessionId={sessionId} />}
        {/* Keyed, as it goes on showing its last file while it closes: that of
            another chat would get this one's rules. */}
        {!isMobile && sessionId && (
          <ArtifactPanel key={sessionId} sessionId={sessionId} />
        )}
      </RoutineRunMedia>
    </div>
  );
}

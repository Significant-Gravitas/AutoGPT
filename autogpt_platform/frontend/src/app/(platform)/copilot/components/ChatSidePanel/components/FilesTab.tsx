"use client";

import { SlideSwap } from "@/components/molecules/SlideSwap/SlideSwap";
import type { ContextPanelExpert } from "../../../store";
import { WorkspaceFileCards } from "../../WorkspaceFileCards/WorkspaceFileCards";
import type { PanelStack } from "./PanelStack/usePanelStack";
import { SessionFilesView } from "./SessionFilesView";

/** What the Files tab can open in place. */
export type FilesView = "all-files" | "documents";

interface Props {
  sessionId: string;
  expert: ContextPanelExpert | null;
  /** Held by the panel, which hides its tabs while the full list is open. */
  stack: PanelStack<FilesView>;
}

/** The chat's files in short cards; Show more opens the whole list in
 *  place, one step over the tab. */
export function FilesTab({ sessionId, expert, stack }: Props) {
  const { rootRef, viewRef, current, viewKey, direction, push, pop } = stack;

  return (
    <div ref={rootRef}>
      <SlideSwap viewKey={viewKey} direction={direction}>
        <div ref={viewRef} data-view-key={viewKey}>
          {current ? (
            <SessionFilesView
              sessionId={sessionId}
              scope={current === "documents" ? "documents" : "all"}
              expertId={expert?.id}
              onBack={pop}
            />
          ) : (
            <WorkspaceFileCards
              sessionId={sessionId}
              expert={expert}
              showActivity={false}
              onShowAllFiles={() => push("all-files")}
              onShowAllDocuments={() => push("documents")}
            />
          )}
        </div>
      </SlideSwap>
    </div>
  );
}

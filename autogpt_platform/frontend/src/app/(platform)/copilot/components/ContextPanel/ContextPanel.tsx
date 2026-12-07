"use client";

import { Text } from "@/components/atoms/Text/Text";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { RightPanel } from "@/components/layout/RightPanel/RightPanel";
import {
  MAX_CONTEXT_PANEL_WIDTH,
  MIN_CONTEXT_PANEL_WIDTH,
  PANEL_RESERVED_WIDTH,
  type ContextPanelTab,
  useCopilotUIStore,
} from "../../store";
import { WorkspaceFileCards } from "../WorkspaceFileCards/WorkspaceFileCards";
import { ArtifactsTab } from "./components/ArtifactsTab/ArtifactsTab";
import { IntegrationsTab } from "./components/IntegrationsTab/IntegrationsTab";
import { useContextPanel } from "./useContextPanel";

interface Props {
  sessionId: string | null;
  mobile?: boolean;
}

const TAB_TITLES: Record<ContextPanelTab, string> = {
  files: "Files",
  activity: "Activity",
  profile: "Profile",
  artifacts: "Artifacts",
  integrations: "Integrations",
};

const TAB_DESCRIPTIONS: Record<ContextPanelTab, string> = {
  files: "Files from this chat.",
  activity: "Runs and schedules from this chat.",
  profile: "Who this chat is with.",
  artifacts: "Artifacts from this chat to preview.",
  integrations: "The tools this chat's expert can use.",
};

export function ContextPanel({ sessionId, mobile }: Props) {
  const expert = useCopilotUIStore((s) => s.contextPanelExpert);
  const {
    activeTab,
    showExpanded,
    closeArtifactPanel,
    contextPanelWidth,
    setContextPanelWidth,
  } = useContextPanel();

  // The mobile sheet titles itself in its header; the artifacts library
  // brings its own toolbar.
  const showTitle = !mobile && activeTab !== "artifacts";

  const content = (
    <div className="flex min-h-0 flex-1 flex-col">
      {showTitle && (
        <Text
          variant="large"
          weight="semibold"
          leading="6"
          as="h2"
          tone="primary"
          className="mx-6 mt-6 mb-1 shrink-0"
        >
          {TAB_TITLES[activeTab]}
        </Text>
      )}
      {activeTab === "artifacts" ? (
        <ArtifactsTab sessionId={sessionId} />
      ) : (
        <div className="min-h-0 flex-1 overflow-y-auto p-3 pt-4">
          {activeTab === "integrations" ? (
            <IntegrationsTab />
          ) : sessionId ? (
            <WorkspaceFileCards sessionId={sessionId} expert={expert} />
          ) : null}
        </div>
      )}
    </div>
  );

  if (mobile) {
    return (
      <Sheet
        open={showExpanded}
        onOpenChange={(open) => !open && closeArtifactPanel()}
      >
        <SheetContent
          side="right"
          className="flex w-full flex-col p-0 sm:max-w-full"
        >
          <SheetHeader className="mt-12 px-6 pt-2 pb-1 text-left">
            <SheetTitle>
              <Text as="span" variant="lead" weight="semibold" tone="primary">
                {TAB_TITLES[activeTab]}
              </Text>
            </SheetTitle>
            <SheetDescription className="sr-only">
              {TAB_DESCRIPTIONS[activeTab]}
            </SheetDescription>
          </SheetHeader>
          {content}
        </SheetContent>
      </Sheet>
    );
  }

  return (
    <RightPanel
      data-context-panel
      open={showExpanded}
      width={contextPanelWidth}
      onWidthChange={setContextPanelWidth}
      minWidth={MIN_CONTEXT_PANEL_WIDTH}
      maxWidth={MAX_CONTEXT_PANEL_WIDTH}
      reservedWidth={PANEL_RESERVED_WIDTH}
    >
      {content}
    </RightPanel>
  );
}

"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useEffect } from "react";
import { useOrgTeamStore } from "@/services/org-team/store";
import { environment } from "@/services/environment";

import { MemoryLearningSection } from "./components/MemoryLearningSection";
import { UnavailableMemorySettings } from "./components/UnavailableMemorySettings";
import { EraseMemoryCard } from "./components/EraseMemoryCard";
import { MemoryChatPanel } from "./components/MemoryChatPanel/MemoryChatPanel";
import { useMemoryChatPanel } from "./components/MemoryChatPanel/useMemoryChatPanel";
import { RecentMemoriesCard } from "./components/RecentMemoriesCard";
import { ScopeCard } from "./components/ScopeCard";
import { SummaryCard } from "./components/SummaryCard";
import { UnderstandingCard } from "./components/UnderstandingCard/UnderstandingCard";
import { useLearningHistory } from "./useLearningHistory";
import { useMemoryPage } from "./useMemoryPage";

export default function SettingsMemoryPage() {
  // Rebuilt on an organization switch only, never as the workspace first loads.
  const switchCount = useOrgTeamStore((state) => state.switchCount);
  return <SettingsMemoryContent key={switchCount} />;
}

function SettingsMemoryContent() {
  useEffect(() => {
    document.title = "Memory – AutoGPT Platform";
  }, []);

  if (!environment.isGraphMemoryAvailable()) {
    return <UnavailableMemorySettings />;
  }

  return <MemorySettings />;
}

function MemorySettings() {
  const {
    scopeExpertID,
    selectScope,
    experts,
    scopeName,
    facts,
    isLoadingFacts,
    isFactsError,
    factsError,
    refetchFacts,
    memoryCount,
    forgetFact,
    forgettingUuid,
    eraseScope,
    isErasing,
  } = useMemoryPage();

  const chatPanel = useMemoryChatPanel({ scopeExpertID });
  const learning = useLearningHistory(scopeExpertID);
  const { offReason: chatOffReason, isLoading: isChatComing } = useChatWork();
  const isAnythingOff =
    chatOffReason !== null || (!isChatComing && learning.decisions.length > 0);

  return (
    <div className="flex flex-col gap-4">
      <header className="flex min-w-0 flex-col pb-2 pl-4">
        <Text variant="h4" as="h1">
          Memory
        </Text>
        <Text variant="body" tone="body" className="mt-4 max-w-[600px]">
          {"What AutoGPT remembers about you — and who remembers it."}
        </Text>
      </header>

      {isAnythingOff ? (
        <PlanLine
          place={chatOffReason === null ? "memory" : "page"}
          className="pl-4"
        />
      ) : null}

      <ScopeCard
        scopeExpertID={scopeExpertID}
        experts={experts}
        onSelect={selectScope}
      />

      <SummaryCard
        scopeExpertID={scopeExpertID}
        scopeName={scopeName}
        offReason={chatOffReason}
        onViewSummary={() => void chatPanel.openWithSeed("summary")}
      />

      {scopeExpertID === null ? <UnderstandingCard /> : null}

      {isFactsError ? (
        <ErrorCard
          responseError={factsError || undefined}
          context="memory"
          onRetry={refetchFacts}
        />
      ) : (
        <RecentMemoriesCard
          facts={facts}
          isLoading={isLoadingFacts}
          forgettingUuid={forgettingUuid}
          chatOffReason={chatOffReason}
          onForget={forgetFact}
          onForgetTopic={() => void chatPanel.openWithSeed("forget")}
        />
      )}

      <MemoryLearningSection learning={learning} experts={experts} />

      <EraseMemoryCard
        scopeName={scopeName}
        memoryCount={memoryCount}
        isErasing={isErasing}
        onErase={eraseScope}
      />

      <MemoryChatPanel
        scopeName={scopeName}
        isOpen={chatPanel.isOpen}
        isStarting={chatPanel.isStarting}
        startError={chatPanel.startError}
        sessionId={chatPanel.sessionId}
        organizationId={chatPanel.organizationId}
        messages={chatPanel.messages}
        status={chatPanel.status}
        error={chatPanel.error}
        queuedMessages={chatPanel.queuedMessages}
        isTurnSettling={chatPanel.isTurnSettling}
        onSend={chatPanel.onSend}
        pendingSend={chatPanel.pendingSend}
        onBackendTurn={chatPanel.followBackendTurn}
        onStop={chatPanel.stop}
        onRetry={chatPanel.retryStart}
        onClose={chatPanel.close}
      />
    </div>
  );
}

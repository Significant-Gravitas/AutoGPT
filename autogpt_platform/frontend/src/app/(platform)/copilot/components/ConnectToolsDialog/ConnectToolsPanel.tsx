"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ConnectMethodView } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/ConnectMethodView/ConnectMethodView";
import type { ConnectableProvider } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { duration, ease } from "@/components/styles/motion";
import { isKey } from "@/lib/keyboard";
import {
  Add01Icon,
  CheckmarkCircle02Icon,
  Plug01Icon,
  Search01Icon,
} from "@hugeicons/core-free-icons";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import Image from "next/image";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { useEffect, useState, type MutableRefObject } from "react";
import { ConnectProviderRow } from "./ConnectProviderRow";
import type { ConnectToolsSurface } from "./connectToolsTracking";
import { useConnectToolsPanel } from "./useConnectToolsPanel";

interface Props {
  onBack: () => void;
  onNext: () => void;
  /** Footer wording; the defaults read as a step in a longer flow. */
  backLabel?: string;
  nextLabel?: string;
  /** Subtitle under the heading when rendered as an onboarding step. */
  subtitle?: string;
  /** Where the panel is mounted, recorded on PostHog connect events. */
  surface?: ConnectToolsSurface;
  /** Optional ref populated with a dismiss tracker for modal backdrop close. */
  onDismissRef?: MutableRefObject<(() => void) | null>;
  /** Whether pressing Escape on the provider list triggers `onBack` (true in modal dialogs). */
  closeOnEscape?: boolean;
}

const stepVariants = {
  initial: (direction: number) => ({ x: 16 * direction, opacity: 0 }),
  active: { x: 0, opacity: 1 },
  exit: (direction: number) => ({ x: -16 * direction, opacity: 0 }),
};

const reducedVariants = {
  initial: { opacity: 0 },
  active: { opacity: 1 },
  exit: { opacity: 0 },
};

const STEP_TRANSITION = { duration: duration.fast, ease: ease.out };

function onboardingSubtitle({
  hasConversationPicks,
  hasInboxPicks,
  getToWork,
}: {
  hasConversationPicks: boolean;
  hasInboxPicks: boolean;
  getToWork: string;
}) {
  if (hasConversationPicks && hasInboxPicks) {
    return `Connect the tools from our conversation and your inbox ${getToWork}.`;
  }
  if (hasConversationPicks) {
    return `Connect the tools from our conversation ${getToWork}.`;
  }
  if (hasInboxPicks) {
    return `Connect the tools we found in your stack ${getToWork}.`;
  }
  return `Connect the tools you use every day ${getToWork}.`;
}

// The provider picker embedded in the post-paywall onboarding step and the
// first-run walkthrough dialog: same list → detail flow as
// ConnectServiceDialog, but connecting never closes the host — success slides
// back to the list so more tools can be wired up in one go.
export function ConnectToolsPanel({
  onBack,
  onNext,
  backLabel = "Back",
  nextLabel = "Next",
  subtitle,
  surface = "tour_dialog",
  onDismissRef,
  closeOnEscape = true,
}: Props) {
  const {
    query,
    setQuery,
    providers,
    recommendedProviders,
    inboxProviders,
    inboxSourceLabel,
    isPersonalized,
    isLoading,
    isError,
    error,
    refetch,
    selectedProvider,
    direction,
    connectedProviders,
    connectedInSessionCount,
    selectedMethod,
    setSelectedMethod,
    apiKeyForm,
    handleApiKeySubmit,
    mcpSignIn,
    isShowingMcpPanel,
    showContinue,
    isContinueDisabled,
    isConnecting,
    oauthServer,
    handleSelect,
    handleBackToList,
    handleInlineConnectSuccess,
    handleContinue,
    trackCompletion,
  } = useConnectToolsPanel({ surface });
  const reduceMotion = useReducedMotion();
  const variants = reduceMotion ? reducedVariants : stepVariants;

  function handleBackExit() {
    trackCompletion("skip");
    onBack();
  }

  function handleNextExit() {
    trackCompletion("continue");
    onNext();
  }

  useEffect(() => {
    if (!onDismissRef) return;
    onDismissRef.current = () => trackCompletion("dismiss");
    return () => {
      onDismissRef.current = null;
    };
  });

  // Escape steps back one level (detail → list → out) instead of closing
  // whatever hosts the panel, which would drop a half-typed API key.
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (!isKey(event, "Escape")) return;
      if (selectedProvider) {
        handleBackToList();
        return;
      }
      if (!closeOnEscape) return;
      trackCompletion("dismiss");
      onBack();
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    selectedProvider,
    closeOnEscape,
    handleBackToList,
    onBack,
    trackCompletion,
  ]);

  const { getToWork } = useExpertsLabels();
  const primaryOrigin = isPersonalized
    ? "conversation_pick"
    : "popular_fallback";
  const effectiveSubtitle =
    subtitle ??
    (surface === "onboarding_step"
      ? onboardingSubtitle({
          hasConversationPicks: isPersonalized,
          hasInboxPicks: inboxProviders.length > 0,
          getToWork,
        })
      : undefined);

  return (
    <div className="flex flex-col gap-4 px-5 pt-4 pb-5">
      <div className="flex items-start justify-between gap-3">
        <div className="flex flex-col gap-1">
          <Text variant="h5" tone="primary">
            Connect your tools
          </Text>
          {effectiveSubtitle && (
            <Text variant="small" tone="muted">
              {effectiveSubtitle}
            </Text>
          )}
        </div>
        {connectedInSessionCount > 0 && (
          <span className="inline-flex shrink-0 items-center gap-1 rounded-pill bg-success-surface px-2.5 py-1 text-caption font-medium text-success">
            <Icon icon={CheckmarkCircle02Icon} size={14} tone="success" />
            {connectedInSessionCount} connected
          </span>
        )}
      </div>

      <div className="overflow-hidden">
        <AnimatePresence mode="wait" initial={false} custom={direction}>
          {selectedProvider ? (
            <motion.div
              key={`detail-${selectedProvider.id}`}
              custom={direction}
              variants={variants}
              initial="initial"
              animate="active"
              exit="exit"
              transition={STEP_TRANSITION}
            >
              <ConnectMethodView
                provider={selectedProvider}
                selectedMethod={selectedMethod}
                onSelectMethod={setSelectedMethod}
                apiKeyForm={apiKeyForm}
                onApiKeySubmit={handleApiKeySubmit}
                oauthServer={oauthServer}
                mcpSignIn={mcpSignIn}
                // Without this, approving on the phone or finishing MCP OAuth
                // drops the user back on the initial "Connect <provider>"
                // screen, which reads as a failure. All flows return to the list.
                onInlineConnectSuccess={handleInlineConnectSuccess}
              />
            </motion.div>
          ) : (
            <motion.div
              key="list"
              custom={direction}
              variants={variants}
              initial="initial"
              animate="active"
              exit="exit"
              transition={STEP_TRANSITION}
              className="flex flex-col gap-4"
            >
              {isLoading ? (
                <div className="flex flex-col gap-2">
                  {[0, 1, 2].map((row) => (
                    <Skeleton key={row} className="h-14 w-full rounded-md" />
                  ))}
                </div>
              ) : isError ? (
                <ErrorCard
                  context="providers"
                  responseError={
                    error instanceof Error
                      ? { message: error.message }
                      : undefined
                  }
                  onRetry={() => refetch()}
                />
              ) : (
                <div className="flex flex-col gap-4">
                  <div className="relative w-full">
                    <Icon
                      icon={Search01Icon}
                      size={16}
                      tone="subtle"
                      className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2"
                    />
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Search services..."
                      aria-label="Search services"
                      className="h-9 w-full rounded-md border border-border-base bg-surface pr-3 pl-9 text-body leading-5.5 text-foreground-strong transition-colors placeholder:text-foreground-subtle focus:border-action-hover focus:outline-none"
                    />
                  </div>

                  {query.trim() ? (
                    providers.length === 0 ? (
                      <div className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border-base py-8 text-center">
                        <Icon icon={Plug01Icon} size={16} tone="subtle" />
                        <Text variant="body" tone="secondary">
                          {`No services match "${query.trim()}"`}
                        </Text>
                      </div>
                    ) : (
                      <ul className="grid max-h-[13.5rem] grid-cols-2 gap-2 overflow-y-auto pr-1">
                        {providers.map((provider) => (
                          <li key={provider.id}>
                            <ConnectProviderRow
                              provider={provider}
                              onSelect={(id) => handleSelect(id, "search")}
                              isConnected={connectedProviders.has(provider.id)}
                            />
                          </li>
                        ))}
                      </ul>
                    )
                  ) : recommendedProviders.length > 0 ? (
                    <>
                      <div className="flex flex-col gap-2">
                        <Text variant="eyebrow" as="span">
                          {isPersonalized
                            ? "Recommended from our conversation"
                            : "Popular places to start"}
                        </Text>
                        <ul className="grid grid-cols-2 gap-2">
                          {recommendedProviders.map((provider) => (
                            <li key={provider.id}>
                              <ConnectProviderRow
                                provider={provider}
                                onSelect={(id) =>
                                  handleSelect(id, primaryOrigin)
                                }
                                isConnected={connectedProviders.has(
                                  provider.id,
                                )}
                                description={provider.description}
                              />
                            </li>
                          ))}
                        </ul>
                      </div>
                      {inboxProviders.length > 0 && (
                        <div className="flex flex-col gap-2">
                          <Text variant="eyebrow" as="span">
                            {`Also found in your ${inboxSourceLabel}`}
                          </Text>
                          <ul
                            aria-label={`Tools found in your ${inboxSourceLabel}`}
                            className="flex flex-wrap gap-1.5"
                          >
                            {inboxProviders.map((provider) => (
                              <li key={provider.id}>
                                <InboxProviderChip
                                  provider={provider}
                                  isConnected={connectedProviders.has(
                                    provider.id,
                                  )}
                                  onSelect={(id) =>
                                    handleSelect(id, "inbox_chip")
                                  }
                                />
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  ) : inboxProviders.length > 0 ? (
                    <div className="flex flex-col gap-2">
                      <Text variant="eyebrow" as="span">
                        {`Found in your ${inboxSourceLabel}`}
                      </Text>
                      <ul className="grid grid-cols-2 gap-2">
                        {inboxProviders.map((provider) => (
                          <li key={provider.id}>
                            <ConnectProviderRow
                              provider={provider}
                              onSelect={(id) => handleSelect(id, "inbox_chip")}
                              isConnected={connectedProviders.has(provider.id)}
                              description={provider.description}
                            />
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : (
                    <Text
                      variant="body"
                      tone="secondary"
                      className="text-center"
                    >
                      Search to find a service to connect.
                    </Text>
                  )}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {!isShowingMcpPanel && (
        <div className="flex items-center justify-end gap-2">
          {selectedProvider ? (
            <>
              <Button
                variant="outline"
                size="xs"
                shape="sharp"
                onClick={handleBackToList}
              >
                Back
              </Button>
              {showContinue && (
                <Button
                  variant="primary"
                  size="xs"
                  shape="sharp"
                  disabled={isContinueDisabled}
                  loading={isConnecting}
                  onClick={handleContinue}
                >
                  {isConnecting ? "Connecting…" : "Continue"}
                </Button>
              )}
            </>
          ) : (
            <>
              <Button
                variant="outline"
                size="xs"
                shape="sharp"
                onClick={handleBackExit}
              >
                {backLabel}
              </Button>
              <Button
                variant="primary"
                size="xs"
                shape="sharp"
                onClick={handleNextExit}
              >
                {nextLabel}
              </Button>
            </>
          )}
        </div>
      )}
    </div>
  );
}

function InboxProviderChip({
  provider,
  isConnected,
  onSelect,
}: {
  provider: ConnectableProvider;
  isConnected: boolean;
  onSelect: (id: string) => void;
}) {
  const src = integrationIconSrc(provider.iconId ?? provider.id);
  const [brokenSrc, setBrokenSrc] = useState<string | null>(null);
  const broken = !src || brokenSrc === src;

  return (
    <button
      type="button"
      onClick={() => onSelect(provider.id)}
      className="group inline-flex h-8 items-center gap-1.5 rounded-pill border border-border-base bg-surface px-2.5 text-caption font-medium text-foreground-strong transition-colors hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-action-hover focus-visible:outline-none active:bg-surface-hover"
    >
      {broken ? (
        <span
          aria-hidden
          className="flex size-4 shrink-0 items-center justify-center rounded-sm bg-surface-hover text-tiny font-semibold text-foreground-secondary uppercase"
        >
          {provider.name?.charAt(0) ?? provider.id.charAt(0)}
        </span>
      ) : (
        <Image
          src={src}
          alt=""
          width={16}
          height={16}
          loading="lazy"
          className="size-4 shrink-0 object-contain"
          onError={() => setBrokenSrc(src)}
        />
      )}
      <span className="max-w-[9rem] truncate">{provider.name}</span>
      {isConnected ? (
        <Icon
          icon={CheckmarkCircle02Icon}
          size={14}
          tone="success"
          className="shrink-0"
        />
      ) : (
        <Icon icon={Add01Icon} size={12} tone="subtle" className="shrink-0" />
      )}
    </button>
  );
}

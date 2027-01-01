"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import {
  ArrowLeft02Icon,
  ArrowRight02Icon,
  RefreshIcon,
} from "@hugeicons/core-free-icons";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useState } from "react";
import {
  BEAT_KEYS,
  questionId,
  type BeatKey,
  type RaiseFlowItem,
} from "../../flowItems";
import { useConversationScroll } from "../../useConversationScroll";
import { useRaisePage } from "../../useRaisePage";
import { AutoGPTBubble } from "../AutoGPTBubble/AutoGPTBubble";
import { ditherColorsFor } from "../ColorStep/helpers";
import { DitheredWaves } from "../DitheredWaves/DitheredWaves";
import { SoulPreviewPanel } from "../SoulPreviewPanel/SoulPreviewPanel";
import { BeatControl } from "./components/BeatControl";
import { RestartConfirmDialog } from "./components/RestartConfirmDialog";

const STEP_ANIMATION =
  "duration-500 animate-in fade-in slide-in-from-bottom-2 fill-mode-both motion-reduce:animate-none";

interface Props {
  userId: string;
}

export function RaiseFlow({ userId }: Props) {
  const flow = useRaisePage(userId);
  const { offReason } = useOrgWork();
  const {
    hasStarted,
    items,
    name,
    category,
    jobTitle,
    color,
    avatarUrl,
    about,
    voiceLabel,
    kit,
    canGoBack,
    startRaising,
    restart,
    goBack,
    revealStep,
  } = flow;
  const { scrollRef, canScrollUp, canScrollDown } = useConversationScroll();
  const [isRestartOpen, setIsRestartOpen] = useState(false);
  const [seenMessageIds] = useState(
    () =>
      new Set(
        items.filter((item) => item.kind === "message").map((item) => item.id),
      ),
  );

  function renderItem(item: RaiseFlowItem) {
    if (item.kind === "startButton") {
      return (
        <div key={item.id} className={`flex delay-700 ${STEP_ANIMATION}`}>
          <WorkButton
            offReason={hasStarted ? null : offReason}
            variant="secondary"
            size="small"
            className="-ml-3"
            onClick={startRaising}
            disabled={hasStarted}
          >
            {hasStarted ? "Setting up expert now" : "Create Expert"}
            {hasStarted ? null : <Icon icon={ArrowRight02Icon} size={14} />}
          </WorkButton>
        </div>
      );
    }
    if (item.kind === "step") {
      return (
        <div key={item.id} id={item.id} className={STEP_ANIMATION}>
          <BeatControl beat={item.beat} flow={flow} />
        </div>
      );
    }
    return (
      <AutoGPTBubble
        key={item.id}
        id={item.id}
        text={item.text}
        animate={!seenMessageIds.has(item.id)}
        onTypingComplete={revealOnTyped(item.id, revealStep)}
      />
    );
  }

  return (
    <main className="min-h-screen bg-canvas lg:h-screen lg:overflow-hidden">
      <div className="grid w-full items-stretch lg:h-full lg:grid-cols-2">
        <div className="relative order-2 lg:order-1 lg:h-screen">
          <div
            ref={scrollRef}
            role="log"
            aria-live="polite"
            aria-relevant="additions text"
            aria-label="Expert creation conversation"
            className="scrollbar-none flex flex-col gap-4 px-4 pt-6 pb-16 sm:px-6 lg:h-full lg:overflow-y-auto lg:px-8"
          >
            <PlanLine className="mb-2" />
            {items.map(renderItem)}
          </div>
          <ScrollFade edge="top" isVisible={canScrollUp} />
          <ScrollFade edge="bottom" isVisible={canScrollDown} />
        </div>

        <div className="relative order-1 m-2 overflow-hidden rounded-5xl bg-surface-hover/40 lg:order-2">
          <DitheredWaves
            className="absolute inset-0"
            colors={ditherColorsFor(color)}
          />
          <div className="absolute top-4 left-4 z-raised flex gap-2 sm:top-6 sm:left-6">
            <Button
              variant="icon"
              size="icon-sm"
              shape="pill"
              aria-label="Back"
              className="size-9"
              onClick={goBack}
              disabled={!canGoBack}
            >
              <Icon
                icon={ArrowLeft02Icon}
                size={16}
                tone={canGoBack ? "emphasis" : undefined}
              />
            </Button>
            <Button
              variant="icon"
              size="icon-sm"
              shape="pill"
              aria-label="Start over"
              className="size-9"
              onClick={() => setIsRestartOpen(true)}
            >
              <Icon icon={RefreshIcon} size={16} tone="emphasis" />
            </Button>
          </div>

          <div className="relative flex h-full items-center justify-center p-4 sm:p-6">
            <SoulPreviewPanel
              name={name}
              category={category}
              jobTitle={jobTitle}
              avatarUrl={avatarUrl || null}
              color={color}
              about={about}
              voiceLabel={voiceLabel}
              kit={kit}
            />
          </div>
        </div>
      </div>
      <RestartConfirmDialog
        open={isRestartOpen}
        onOpenChange={setIsRestartOpen}
        onConfirm={() => {
          setIsRestartOpen(false);
          restart();
        }}
      />
    </main>
  );
}

// Each question hands off to the controls it introduces once it has finished
// typing, so nothing appears mid-sentence.
function revealOnTyped(id: string, reveal: (beat: BeatKey) => void) {
  const beat = BEAT_KEYS.find((key) => questionId(key) === id);
  return beat ? () => reveal(beat) : undefined;
}

// Signals there is more conversation past the edge, fading into the page
// background so it reads as depth rather than a border.
function ScrollFade({
  edge,
  isVisible,
}: {
  edge: "top" | "bottom";
  isVisible: boolean;
}) {
  return (
    <div
      aria-hidden
      className={cn(
        "pointer-events-none absolute inset-x-0 h-16 transition-opacity duration-200",
        edge === "top"
          ? "top-0 bg-gradient-to-b from-canvas to-transparent"
          : "bottom-0 bg-gradient-to-t from-canvas to-transparent",
        isVisible ? "opacity-100" : "opacity-0",
      )}
    />
  );
}

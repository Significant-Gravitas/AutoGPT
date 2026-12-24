"use client";

import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import {
  GREETING_ORB_LAYOUT_ID,
  ORB_FLIP_TRANSITION,
  ORB_FLIP_TRANSITION_REDUCED,
} from "../../helpers/greetingOrb";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
  TooltipPortal,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { motion, useReducedMotion } from "framer-motion";
import { useState } from "react";
import { SuggestedTasksBlock } from "../SuggestedTasks/SuggestedTasksBlock";
import type { useCollapsedSuggestions } from "../SuggestedTasks/useCollapsedSuggestions";
import type { useSuggestedTasks } from "../SuggestedTasks/useSuggestedTasks";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  name: string | null;
  greeting: string;
  suggestions: ReturnType<typeof useSuggestedTasks>;
  collapse: ReturnType<typeof useCollapsedSuggestions>;
  transcript?: string;
  disabled?: boolean;
}

// Otto's avatar travels into this card's heading from the loader, so the
// heading is revealed on its arrival and everything below waits for the
// trip to finish.
const HEADING_START = 0.2;
const GREETING_START = 0.5;
const GREETING_DURATION = 0.45;
const ROW_START_BUFFER = 0.3;
const FOOTER_BUFFER = 0.35;

// One reveal schedule shared with EmptySession so the composer can enter
// after everything here has finished. The greeting lands in one piece, the
// prompt list follows as one block, then the footer, then the composer.
export function introRevealTimings() {
  const promptsStart = GREETING_START + GREETING_DURATION + ROW_START_BUFFER;
  const footerStart = promptsStart + FOOTER_BUFFER;
  const composerStart = footerStart + 0.4;
  return { promptsStart, footerStart, composerStart };
}

// The first thing a user sees after onboarding. Replaces the regular
// empty-session hero entirely: heading first, then the greeting word by
// word, then the prompt rows one after another, footer line last.
export function OnboardingIntroCard({
  name,
  greeting,
  suggestions,
  collapse,
  transcript = "",
  disabled = false,
}: Props) {
  const prefersReducedMotion = useReducedMotion();
  const [isCopied, setIsCopied] = useState(false);
  const hasTasks = suggestions.tasks.length > 0;
  const isListHeld = hasTasks && !suggestions.isRosterLoaded;
  const { toast } = useToast();

  async function handleCopyTranscript() {
    // Denied clipboard permission, or a non-secure origin. Showing the
    // tick regardless would claim a copy that never happened.
    try {
      await navigator.clipboard.writeText(transcript);
    } catch {
      toast({
        title: "Could not copy the transcript",
        description: "Your browser blocked clipboard access.",
        variant: "destructive",
      });
      return;
    }
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  }
  const { promptsStart, footerStart } = introRevealTimings();

  function reveal(delay: number) {
    if (prefersReducedMotion) {
      return {
        initial: { opacity: 0 },
        animate: { opacity: 1 },
        transition: { duration: duration.slow, delay },
      };
    }
    return {
      initial: { opacity: 0, y: 10, filter: "blur(4px)" },
      animate: { opacity: 1, y: 0, filter: "blur(0px)" },
      transition: { duration: duration.slower, ease: ease.out, delay },
    };
  }

  return (
    <div
      className="mb-8 w-full max-w-[48rem] text-left"
      data-testid="onboarding-intro-card"
    >
      <div className="mb-4 flex items-center gap-3">
        {/* Not revealed — it flies in from the loader's centre under its
            own layout animation. Fading it too would fight that trip. */}
        <motion.span
          layoutId={GREETING_ORB_LAYOUT_ID}
          transition={
            prefersReducedMotion
              ? ORB_FLIP_TRANSITION_REDUCED
              : ORB_FLIP_TRANSITION
          }
          className="relative block size-10 shrink-0"
        >
          <AutopilotAvatar size={40} transparent className="size-full" />
        </motion.span>
        <motion.div className="min-w-0" {...reveal(HEADING_START)}>
          <Text
            variant="large"
            weight="medium"
            tone="primary"
            className="break-words"
          >
            Hey
            {name ? (
              <>
                , <span className="text-foreground-strong">{name}</span>
              </>
            ) : (
              " there"
            )}
          </Text>
        </motion.div>
        {transcript && (
          <motion.div className="ml-auto" {...reveal(HEADING_START)}>
            <Tooltip inheritDelay>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  onClick={handleCopyTranscript}
                  aria-label="Copy your recording's transcript"
                  className="rounded-pill p-2 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
                >
                  {isCopied ? (
                    <Icon icon={Tick02Icon} size={16} tone="success" />
                  ) : (
                    <Icon icon={Copy01Icon} size={16} />
                  )}
                </button>
              </TooltipTrigger>
              <TooltipPortal>
                <TooltipContent>
                  {isCopied ? "Copied!" : "Copy everything you told me"}
                </TooltipContent>
              </TooltipPortal>
            </Tooltip>
          </motion.div>
        )}
      </div>

      <motion.div {...reveal(GREETING_START)}>
        <Text variant="large" tone="secondary" className="text-pretty">
          {greeting}
        </Text>
      </motion.div>

      {hasTasks && (
        <motion.div {...reveal(promptsStart)} className="mt-5">
          <SuggestedTasksBlock
            suggestions={suggestions}
            collapse={collapse}
            disabled={disabled}
            showTeam
          />
        </motion.div>
      )}

      {/* Folded away with the list, and held back with it while the team
          can't be read: it would point at a list that isn't there. */}
      {(hasTasks && collapse.isCollapsed) || isListHeld ? null : (
        <motion.div {...reveal(footerStart)}>
          <Text variant="body" tone="muted" className="mt-5">
            {hasTasks
              ? "Want to do something else? Just write it in the textbox below."
              : "Tell me what you'd like to start with in the textbox below."}
          </Text>
        </motion.div>
      )}
    </div>
  );
}

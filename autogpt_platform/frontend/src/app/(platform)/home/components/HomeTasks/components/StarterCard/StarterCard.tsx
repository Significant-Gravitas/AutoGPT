import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskStarterView } from "../../types";
import { type AutoFocus, useFocusOnMount } from "../../useFocusOnMount";
import { AskLines } from "../AskCard/components/AskLines";
import { CardShell } from "../CardShell/CardShell";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { LabelPill } from "../LabelPill/LabelPill";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { starterReason } from "./helpers";
import { WhatYouGet } from "./WhatYouGet";

interface Props {
  starter: HomeTaskStarterView;
  isStarting?: boolean;
  canStart?: boolean;
  /** Set when the person moved to this starter: focus goes to its ask. */
  autoFocus?: AutoFocus;
  onStart: (starter: HomeTaskStarterView) => void;
  /** Leads with the next starter; none when this is the only one. */
  onAnother?: () => void;
}

/** The first visit's one starter, the width of Home: why it is offered, the
 *  ask, and what the customer will get beside it when the plan stored it. */
export function StarterCard({
  starter,
  isStarting = false,
  canStart = true,
  autoFocus = null,
  onStart,
  onAnother,
}: Props) {
  const headingId = useId();
  useFocusOnMount(headingId, autoFocus);
  const reason = starterReason(starter.why);
  const gets = starter.gets ?? [];
  return (
    <CardShell
      labelledBy={headingId}
      stackWork
      main={
        <>
          <ExpertByline expert={starter.expert} />
          {reason ? (
            <div className="mt-4 flex">
              {reason.label ? (
                <LabelPill slot="because" label={reason.label}>
                  {reason.text}
                </LabelPill>
              ) : (
                <WhyNowPill>{reason.text}</WhyNowPill>
              )}
            </div>
          ) : null}
          <Text
            id={headingId}
            tabIndex={-1}
            as="h3"
            variant="h4"
            leading="snug"
            className={cn(
              "mb-2 text-balance break-words",
              reason ? "mt-2.5" : "mt-4",
            )}
          >
            {starter.ask}
          </Text>
          <AskLines note={starter.note} />
          <div className="mt-auto flex flex-wrap gap-2 pt-4">
            <Button
              loading={isStarting}
              disabled={!canStart}
              onClick={() => onStart(starter)}
            >
              Yes, start
            </Button>
            {onAnother ? (
              <Button
                variant="secondary"
                disabled={isStarting}
                onClick={onAnother}
              >
                Show me another
              </Button>
            ) : null}
          </div>
        </>
      }
      work={gets.length ? <WhatYouGet gets={gets} /> : null}
    />
  );
}

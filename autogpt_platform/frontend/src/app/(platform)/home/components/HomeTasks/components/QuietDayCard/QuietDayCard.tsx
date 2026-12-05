import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskIdeaView } from "../../types";
import { type AutoFocus, useFocusOnMount } from "../../useFocusOnMount";
import { CardShell } from "../CardShell/CardShell";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";

interface Props {
  idea: HomeTaskIdeaView;
  isStarting?: boolean;
  canStart?: boolean;
  /** False when this is the only idea: no other is one click away. */
  hasAnother?: boolean;
  /** Set after "Another idea", whose button leaves with the old idea:
   *  focus goes to the new ask, so it is read out. */
  autoFocus?: AutoFocus;
  onStart: (idea: HomeTaskIdeaView) => void;
  onAnother: () => void;
}

/** A quiet day's one idea, asked by the Expert who would do it. */
export function QuietDayCard({
  idea,
  isStarting = false,
  canStart = true,
  hasAnother = true,
  autoFocus = null,
  onStart,
  onAnother,
}: Props) {
  const headingId = useId();
  useFocusOnMount(headingId, autoFocus);
  return (
    <CardShell
      labelledBy={headingId}
      className="@min-[580px]:max-w-[35rem]"
      main={
        <>
          <ExpertByline expert={idea.expert} />
          <Text
            id={headingId}
            tabIndex={-1}
            as="h2"
            variant="h4"
            leading="snug"
            className="mt-4 mb-2 text-balance break-words"
          >
            {idea.ask}
          </Text>
          {idea.why ? <WhyNowPill variant="calm">{idea.why}</WhyNowPill> : null}
          <div className="flex flex-wrap gap-2 pt-4">
            <Button
              className="min-w-0 flex-1 basis-32"
              loading={isStarting}
              disabled={!canStart}
              onClick={() => onStart(idea)}
            >
              Yes, start
            </Button>
            {hasAnother ? (
              <Button
                variant="secondary"
                className="min-w-0 flex-1 basis-32"
                disabled={isStarting}
                onClick={onAnother}
              >
                Another idea
              </Button>
            ) : null}
          </div>
        </>
      }
    />
  );
}

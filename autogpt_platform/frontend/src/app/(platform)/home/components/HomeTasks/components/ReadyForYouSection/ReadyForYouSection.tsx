import { useSeenWhenShown } from "@/app/(platform)/copilot/components/ChatTasks/useSeenWhenShown";
import { CARD_GRID, isNewResult } from "../../helpers";
import type { HomeTaskCardView } from "../../types";
import type { useCardQueue } from "../../useCardQueue";
import { HomeSection } from "../HomeSection/HomeSection";
import { ResultCard } from "../ResultCard/ResultCard";

interface Props {
  queue: ReturnType<typeof useCardQueue>;
  /** A new result on screen: called once, the first time 30% of its card
   *  is in view, which reports it shown and marks it seen. */
  onShown: (card: HomeTaskCardView) => void;
}

/** Ready for you: every new result at once, then those already seen
 *  today, two to a row from 780 px of Home's width. Each cell is its own
 *  size container. The count says how many are new, and is left out when
 *  none is. Left out with no result. */
export function ReadyForYouSection({ queue, onShown }: Props) {
  if (!queue.results.length) return null;
  const fresh = queue.results.filter(isNewResult).length;
  return (
    <HomeSection
      title="Ready for you"
      count={fresh ? `${fresh} new` : undefined}
    >
      <div className={CARD_GRID}>
        {queue.results.map((card) => (
          <ReadyResult
            key={card.id}
            card={card}
            queue={queue}
            onShown={onShown}
          />
        ))}
      </div>
    </HomeSection>
  );
}

function ReadyResult({
  card,
  queue,
  onShown,
}: Props & { card: HomeTaskCardView }) {
  const seenRef = useSeenWhenShown(isNewResult(card), () => onShown(card));
  return (
    <div ref={seenRef} className="@container">
      <ResultCard
        card={card}
        handlers={queue.handlers}
        autoFocus={queue.focusFor(card.id)}
        className="h-full"
      />
    </div>
  );
}

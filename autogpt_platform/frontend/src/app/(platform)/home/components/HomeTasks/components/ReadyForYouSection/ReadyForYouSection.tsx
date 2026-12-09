import type { HomeTaskCardView } from "../../types";
import type { useCardQueue } from "../../useCardQueue";
import { useCardShown } from "../../useCardShown";
import { HomeSection } from "../HomeSection/HomeSection";
import { ResultCard } from "../ResultCard/ResultCard";

interface Props {
  queue: ReturnType<typeof useCardQueue>;
  /** Each result on screen: shown once, which marks it seen. */
  onShown: (card: HomeTaskCardView) => void;
}

/** Ready for you: every new result at once, two to a row from 780 px of
 *  Home's width. Each card reads its own cell's width, so a half-width
 *  card keeps to one pane. Left out with no new result. */
export function ReadyForYouSection({ queue, onShown }: Props) {
  if (!queue.results.length) return null;
  return (
    <HomeSection title="Ready for you" count={`${queue.results.length} new`}>
      <div className="grid gap-4 @min-[780px]:grid-cols-2">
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
  useCardShown(card, onShown);
  return (
    <div className="@container">
      <ResultCard
        card={card}
        handlers={queue.handlers}
        isSkipped={queue.isSkipped(card)}
        autoFocus={queue.focusFor(card.id)}
        className="h-full"
      />
    </div>
  );
}

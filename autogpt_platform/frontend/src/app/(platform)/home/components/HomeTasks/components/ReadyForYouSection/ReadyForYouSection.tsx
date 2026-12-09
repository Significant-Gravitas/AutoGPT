import { useSeenWhenShown } from "@/app/(platform)/copilot/components/ChatTasks/useSeenWhenShown";
import type { HomeTaskCardView } from "../../types";
import type { useCardQueue } from "../../useCardQueue";
import { HomeSection } from "../HomeSection/HomeSection";
import { ResultCard } from "../ResultCard/ResultCard";

interface Props {
  queue: ReturnType<typeof useCardQueue>;
  /** A result on screen: called once, the first time 30% of its card is in
   *  view, which reports it shown and marks it seen. */
  onShown: (card: HomeTaskCardView) => void;
}

/** Ready for you: every new result at once, two to a row from 780 px of
 *  Home's width. Each cell is its own size container. Left out with no
 *  new result. */
export function ReadyForYouSection({ queue, onShown }: Props) {
  if (!queue.results.length) return null;
  return (
    <HomeSection title="Ready for you" count={`${queue.results.length} new`}>
      <div className="grid gap-3.5 @min-[780px]:grid-cols-2">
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
  const seenRef = useSeenWhenShown(true, () => onShown(card));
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

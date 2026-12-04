import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskIdeaView } from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";

interface Props {
  idea: HomeTaskIdeaView;
  onStart: (idea: HomeTaskIdeaView) => void;
  onAnother: () => void;
}

/** A quiet day's one idea, asked by the Expert who would do it. */
export function QuietDayCard({ idea, onStart, onAnother }: Props) {
  const headingId = useId();
  return (
    <CardShell
      labelledBy={headingId}
      className="@min-[580px]:max-w-[35rem]"
      main={
        <>
          <ExpertByline expert={idea.expert} />
          <Text
            id={headingId}
            as="h2"
            variant="h4"
            leading="snug"
            className="mt-4 mb-2 text-balance break-words"
          >
            {idea.ask}
          </Text>
          <WhyNowPill variant="calm">{idea.why}</WhyNowPill>
          <div className="flex flex-wrap gap-2 pt-4">
            <Button
              className="min-w-0 flex-1 basis-32"
              onClick={() => onStart(idea)}
            >
              Yes, start
            </Button>
            <Button
              variant="secondary"
              className="min-w-0 flex-1 basis-32"
              onClick={onAnother}
            >
              Another idea
            </Button>
          </div>
        </>
      }
    />
  );
}

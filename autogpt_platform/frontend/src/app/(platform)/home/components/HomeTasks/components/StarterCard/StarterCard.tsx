import { useId } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskStarterView } from "../../types";
import { CardShell } from "../CardShell/CardShell";
import { CardTag } from "../CardTag/CardTag";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { StepsPane } from "../StepsPane/StepsPane";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";

interface Props {
  starter: HomeTaskStarterView;
  isStarting?: boolean;
  canStart?: boolean;
  onStart: (starter: HomeTaskStarterView) => void;
}

/** The first visit's one starter task, with the plan beside it. */
export function StarterCard({
  starter,
  isStarting = false,
  canStart = true,
  onStart,
}: Props) {
  const headingId = useId();
  const plan = (
    <StepsPane
      plan
      title={`What ${starter.expert.name} will do`}
      steps={starter.steps.map((name) => ({ name, state: "todo" }))}
      note={starter.note}
    />
  );
  return (
    <CardShell
      labelledBy={headingId}
      main={
        <>
          <ExpertByline
            expert={starter.expert}
            end={<CardTag>Start here</CardTag>}
          />
          <Text
            id={headingId}
            as="h2"
            variant="h4"
            leading="snug"
            className="mt-4 mb-2 text-balance break-words"
          >
            {starter.ask}
          </Text>
          {starter.why ? (
            <WhyNowPill variant="calm">{starter.why}</WhyNowPill>
          ) : null}
          <div className="mt-auto pt-4">
            <Button
              className="w-full"
              loading={isStarting}
              disabled={!canStart}
              onClick={() => onStart(starter)}
            >
              Start
            </Button>
          </div>
          {starter.eta ? (
            <Text
              variant="body-sm"
              tone="muted"
              align="center"
              className="mt-3 mb-1"
            >
              {starter.eta}
            </Text>
          ) : null}
        </>
      }
      work={starter.steps.length ? plan : null}
    />
  );
}

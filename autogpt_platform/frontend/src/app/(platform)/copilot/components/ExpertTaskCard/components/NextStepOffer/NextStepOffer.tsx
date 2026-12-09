import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertAvatar } from "../../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";
import {
  personName,
  type ExpertTaskNextStep,
  type ExpertTaskPerson,
} from "../../helpers";

interface Props {
  expert: ExpertTaskPerson | null;
  nextStep: ExpertTaskNextStep;
  isAnswering?: boolean;
  onAccept?: () => void;
  onDecline?: () => void;
}

/** One next step, asked by the same Expert, with one button that says
 *  what will happen. Never a primary button (part 5.2): a secondary yes and
 *  a quiet "Not now". */
export function NextStepOffer({
  expert,
  nextStep,
  isAnswering,
  onAccept,
  onDecline,
}: Props) {
  return (
    <section
      aria-label="Next step"
      data-testid="expert-task-next-step"
      className="flex flex-col gap-3 border-t border-separator pt-4"
    >
      <div className="flex items-start gap-2.5">
        <ExpertAvatar
          name={personName(expert)}
          avatarUrl={expert?.avatarUrl ?? null}
          color={expert?.color}
          isAutopilot={!expert}
          size="sm"
        />
        <Text
          variant="body-md"
          weight="medium"
          tone="primary"
          className="mt-0.5 min-w-0 flex-1 break-words"
        >
          {nextStep.ask}
        </Text>
      </div>
      <div className="flex flex-wrap gap-2 pl-8">
        <Button
          size="small"
          variant="secondary"
          loading={isAnswering}
          disabled={!onAccept}
          onClick={onAccept}
        >
          {nextStep.button}
        </Button>
        <Button
          size="small"
          variant="ghost"
          tone="quiet"
          disabled={isAnswering || !onDecline}
          onClick={onDecline}
        >
          Not now
        </Button>
      </div>
    </section>
  );
}

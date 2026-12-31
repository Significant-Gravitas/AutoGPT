import { Button } from "@/components/atoms/Button/Button";
import { getExpertsHref } from "./team-expert-href";

/** How long a message with a button stays: to read it, and to reach that. */
export const TIME_TO_PRESS_MS = 10_000;

interface Props {
  label: string;
  /** The team whose experts the page shows then. */
  teamID?: string;
  /** Takes the message away, which would cover the expert it leads to. */
  onPress: () => void;
}

/** On the message after a hire, which is green. */
export function SeeExpertsButton({ label, teamID, onPress }: Props) {
  return (
    <Button
      as="NextLink"
      href={getExpertsHref(teamID)}
      onClick={onPress}
      variant="outline"
      size="small"
      className="border-surface text-foreground-on-color hover:border-surface hover:bg-surface/15 hover:text-foreground-on-color"
    >
      {label}
    </Button>
  );
}

import { Button } from "@/components/atoms/Button/Button";
import { getExpertsHref } from "./team-expert-href";

interface Props {
  label: string;
  /** The team whose experts the page shows then. */
  teamID?: string;
}

/** On the message after a hire, which is green. */
export function SeeExpertsButton({ label, teamID }: Props) {
  return (
    <Button
      as="NextLink"
      href={getExpertsHref(teamID)}
      variant="outline"
      size="small"
      className="border-surface text-foreground-on-color hover:border-surface hover:bg-surface/15 hover:text-foreground-on-color"
    >
      {label}
    </Button>
  );
}

import { useEffect, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { useOrgTeamStore } from "@/services/org-team/store";
import { getExpertsHref } from "./team-expert-href";

/** How long a message with a button stays: to read it, and to reach that. */
export const TIME_TO_PRESS_MS = 10_000;

interface Props {
  label: string;
  /** The organization it was hired in. Another one's page shows others. */
  orgID: string | null;
  /** The team whose experts the page shows then. */
  teamID?: string;
  /** Takes the message away: it would cover the expert it leads to, and leads
   *  nowhere once another organization is open. */
  onClose: () => void;
}

/** On the message after a hire, which is green. */
export function SeeExpertsButton({ label, orgID, teamID, onClose }: Props) {
  const isHere = useOrgTeamStore((state) => state.activeOrgID === orgID);
  const [wasHere] = useState(isHere);
  useEffect(() => {
    if (wasHere && !isHere) onClose();
  }, [wasHere, isHere, onClose]);

  if (!isHere) return null;
  return (
    <Button
      as="NextLink"
      href={getExpertsHref(teamID)}
      onClick={onClose}
      variant="outline"
      size="small"
      className="border-surface text-foreground-on-color hover:border-surface hover:bg-surface/15 hover:text-foreground-on-color"
    >
      {label}
    </Button>
  );
}

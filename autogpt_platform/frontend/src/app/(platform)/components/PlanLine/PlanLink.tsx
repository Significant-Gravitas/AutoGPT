import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import { EmailAutoGPT } from "@/components/contextual/PlanContact/EmailAutoGPT";

interface Props {
  plan: OrgPlanResponse;
  organizationID?: string | null;
  // Not underlined, where it stands apart from the sentence.
  isQuiet?: boolean;
}

// The reader's own fix: a written email to AutoGPT for those who can renew the
// plan, and to its owner for everyone else.
export function PlanLink({ plan, organizationID, isQuiet = false }: Props) {
  const Contact = plan.can_renew ? EmailAutoGPT : AskOwner;
  return (
    <Contact
      organizationID={organizationID}
      look={isQuiet ? "quiet-link" : "link"}
    />
  );
}

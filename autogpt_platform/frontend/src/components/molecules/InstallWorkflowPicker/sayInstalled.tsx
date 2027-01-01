import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { InstalledExpertWorkflow } from "@/app/api/__generated__/models/installedExpertWorkflow";
import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { toast as sonnerToast } from "sonner";

interface Expert {
  id: string;
  name: string;
  organization_id?: string | null;
  team_id?: string | null;
}

interface Args {
  expert: Expert;
  /** The expert's: the one that was added, or the one that was there. */
  workflow:
    | Pick<ExpertWorkflowRef, "name" | "library_agent_id">
    | null
    | undefined;
  alreadyThere: InstalledExpertWorkflow["already_there"];
}

/** Says what an install came to. An expert has a workflow once: nothing is added
 *  where it has one already, be that an older one or a newer. */
export function sayInstalled({ expert, workflow, alreadyThere }: Args) {
  const name = workflow?.name || "this workflow";
  switch (alreadyThere) {
    case "this_version":
      toast({
        title: `Already installed on ${expert.name}`,
        variant: "success",
      });
      return;
    case "newer_version":
      toast({
        title: `${expert.name} already has a newer version of ${name}`,
        description: "Nothing was changed.",
      });
      return;
    case "older_version":
      sayOlder(expert, name, workflow?.library_agent_id);
      return;
    default:
      toast({ title: `Installed on ${expert.name}`, variant: "success" });
      return;
  }
}

function sayOlder(
  expert: Expert,
  workflowName: string,
  libraryAgentID: string | null | undefined,
) {
  const title = `${expert.name} already has an older version of ${workflowName}`;
  if (!libraryAgentID) {
    toast({ title, description: "Nothing was changed." });
    return;
  }
  // Asked again for the same expert, it is said once.
  const key = `older-workflow-${expert.id}-${libraryAgentID}`;
  toast({
    title,
    description:
      "To update it, open the workflow. That updates it for every expert that has it.",
    // Something is left to do: it stays until somebody closes it.
    duration: Infinity,
    replaceKey: key,
    // Whoever gets this may update it: one's own, or, for a team's expert, as
    // somebody who manages the team's experts, which both ask for.
    action: (
      <Button
        as="NextLink"
        href={getLibraryAgentHref(
          libraryAgentID,
          expert.organization_id ?? null,
          expert.team_id ?? null,
        )}
        variant="secondary"
        size="small"
        onClick={() => sonnerToast.dismiss(key)}
      >
        Open workflow
      </Button>
    ),
  });
}

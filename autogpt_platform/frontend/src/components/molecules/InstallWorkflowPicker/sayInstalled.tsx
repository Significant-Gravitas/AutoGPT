import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { InstalledExpertWorkflow } from "@/app/api/__generated__/models/installedExpertWorkflow";
import { Button } from "@/components/atoms/Button/Button";
import { toast } from "@/components/molecules/Toast/use-toast";
import { getLibraryAgentHref } from "@/services/org-team/builder";

interface Args {
  expert: {
    name: string;
    organization_id?: string | null;
    team_id?: string | null;
  };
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
    case null:
      toast({ title: `Installed on ${expert.name}`, variant: "success" });
      return;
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
    case "older_version": {
      const message = toast({
        title: `${expert.name} already has an older version of ${name}`,
        description:
          "To update it, open the workflow. That updates it for every expert that has it.",
        // Something is left to do: it stays until somebody closes it.
        duration: Infinity,
        // Asked again, it is said once.
        replaceKey: `older-workflow-${workflow?.library_agent_id}`,
        // Whoever may install it on the expert may update it there too.
        action: workflow?.library_agent_id ? (
          <Button
            as="NextLink"
            href={getLibraryAgentHref(
              workflow.library_agent_id,
              expert.organization_id ?? null,
              expert.team_id ?? null,
            )}
            variant="secondary"
            size="small"
            onClick={() => message.dismiss()}
          >
            Open workflow
          </Button>
        ) : undefined,
      });
    }
  }
}

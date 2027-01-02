import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError, readRefusal } from "@/lib/api-error";

interface Expert {
  name: string;
  organization_id?: string | null;
}

/** Says why an install was refused, and to try again only where that can help. */
export function sayNotInstalled(expert: Expert, error: unknown) {
  if (
    toastIfPlanRequired(
      error,
      "Installing a workflow needs an active plan",
      expert.organization_id,
    )
  )
    return;
  toast({
    title: `Couldn't install on ${expert.name}`,
    description: explain(expert, error),
    variant: "destructive",
  });
}

function explain(expert: Expert, error: unknown) {
  // The server names what is gone by its id.
  if (error instanceof ApiError && error.status === 404) {
    return `This workflow or ${expert.name} isn't there any more. Load this page again to see which.`;
  }
  return readRefusal(error) ?? "Something went wrong. Please try again.";
}

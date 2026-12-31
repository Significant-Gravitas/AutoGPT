import { useState } from "react";

import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { whoToAsk } from "./owner-message";

export function useAskOwner(organizationID?: string | null) {
  const { plan, orgName } = useOrgPlan(organizationID);
  const { members, viewer, isLoading, refetch } = useOrgPeople(organizationID);
  const [isAsking, setIsAsking] = useState(false);

  async function askOwner() {
    setIsAsking(true);
    if (members.length > 0) return;
    const { isError } = await refetch();
    if (!isError) return;
    setIsAsking(false);
    toast({
      title: "Couldn't load whom to ask",
      description: "Please try again.",
      variant: "destructive",
    });
  }

  const recipients = plan ? whoToAsk(plan, members) : [];
  return {
    // The button waits for the members, but stays while it reads them again.
    plan: isLoading && !isAsking ? undefined : plan,
    orgName,
    viewer,
    recipients,
    isNobodyReachable: members.length > 0 && recipients.length === 0,
    isAsking,
    askOwner: () => void askOwner(),
    stopAsking: () => setIsAsking(false),
  };
}

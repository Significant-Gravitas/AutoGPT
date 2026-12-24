import { useGetExpert } from "@/services/experts/scoped-queries";

interface Args {
  /** The expert the new chat is with; null for Otto. */
  expertID: string | null;
  /** Where the page starts chats with Otto. */
  organizationID: string | null;
}

/**
 * The organization a new chat will run in, whose plan and usage it spends. A
 * team picked on the page is one of that organization's. A chat with an expert
 * runs in the organization saved on the expert, whatever the page has open
 * (`useChatDestination`): the server decides that.
 */
export function useNewChatOrganization({ expertID, organizationID }: Args) {
  const { data: expert, isLoading } = useGetExpert(expertID ?? "", {
    query: {
      enabled: expertID !== null,
      select: (response) => (response.status === 200 ? response.data : null),
      staleTime: 60_000,
    },
  });
  const expertOrganizationID =
    expertID === null ? null : (expert?.organization_id ?? null);
  return {
    organizationID: expertOrganizationID ?? organizationID,
    isSettled: expertOrganizationID !== null,
    isLoading: expertID !== null && isLoading,
  };
}

import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

/** The reader as a member of the company, with their role in it. Null while
 *  the company's members load, and when they couldn't be read. */
export function useCompanyMember(companyID: string | null) {
  const { user, isUserLoading } = useAuth();
  const { data: members, isLoading } = useGetV2ListOrganizationMembers(
    companyID ?? "",
    {
      query: {
        enabled: companyID !== null,
        select: (response) => okData(response) ?? [],
      },
    },
  );
  return {
    member: members?.find((member) => member.user_id === user?.id) ?? null,
    isLoading: isLoading || isUserLoading,
  };
}

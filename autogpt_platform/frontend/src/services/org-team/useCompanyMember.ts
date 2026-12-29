import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

/** The reader as a member of the company, with their role in it. Null until
 *  the company's members have loaded. */
export function useCompanyMember(companyID: string | null) {
  const { user } = useAuth();
  const { data: members } = useGetV2ListOrganizationMembers(companyID ?? "", {
    query: {
      enabled: companyID !== null,
      select: (response) => okData(response) ?? [],
    },
  });
  return members?.find((member) => member.user_id === user?.id) ?? null;
}

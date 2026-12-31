import type { SelectOption } from "@/components/atoms/Select/Select";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ORG_HOME_OPTION_VALUE } from "./helpers";
import { useCanAddCompanyWide } from "./useCanAddCompanyWide";

export type OrganizationOption = "company-wide" | "unrestricted";

interface Params {
  value: string | null;
  onChange: (teamId: string | null) => void;
  organizationOption: OrganizationOption | undefined;
}

export function useTeamPicker({ value, onChange, organizationOption }: Params) {
  const allTeams = useOrgTeamStore((s) => s.teams);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const { canAddCompanyWide } = useCanAddCompanyWide(
    organizationOption === "company-wide",
  );
  const teams = allTeams.filter((team) => team.orgId === activeOrgID);

  const options: SelectOption[] = teams.map((team) => ({
    value: team.id,
    label: team.name,
  }));
  if (organizationOption === "unrestricted") {
    options.push({ value: ORG_HOME_OPTION_VALUE, label: "Organization" });
  } else if (canAddCompanyWide) {
    options.push({ value: ORG_HOME_OPTION_VALUE, label: "Company-wide" });
  }

  function handleChange(next: string) {
    onChange(next === ORG_HOME_OPTION_VALUE ? null : next);
  }

  return { options, selectValue: value ?? ORG_HOME_OPTION_VALUE, handleChange };
}

"use client";

import { useId } from "react";

import { Select } from "@/components/atoms/Select/Select";
import { TeamsNotLoaded } from "./TeamsNotLoaded";
import type { useCreateTeamSelection } from "./useCreateTeamSelection";
import { useTeamPicker, type OrganizationOption } from "./useTeamPicker";

interface Props {
  // What the screen's `useCreateTeamSelection` says, which also checks the
  // organization the work goes to.
  selection: Pick<
    ReturnType<typeof useCreateTeamSelection>,
    "teamId" | "setTeamId" | "hasTeams" | "teamsFailed" | "retryTeams"
  >;
  // Whether the list ends with the organization itself: "company-wide" for
  // what is saved in its own place, "unrestricted" for a key that isn't kept
  // to a team. Left out, only teams are offered.
  organizationOption?: OrganizationOption;
  label?: string;
  hideLabel?: boolean;
  className?: string;
  wrapperClassName?: string;
}

// Which team something new goes to. Says so if the teams could not be loaded,
// and renders nothing where there is no team to pick.
export function TeamPicker({
  selection,
  organizationOption,
  label = "Team",
  hideLabel,
  className,
  wrapperClassName,
}: Props) {
  const id = useId();
  const { teamId, setTeamId, hasTeams, teamsFailed, retryTeams } = selection;
  const { options, selectValue, handleChange } = useTeamPicker({
    value: teamId,
    onChange: setTeamId,
    organizationOption: hasTeams ? organizationOption : undefined,
  });

  if (teamsFailed) return <TeamsNotLoaded onRetry={retryTeams} />;
  if (!hasTeams) return null;

  return (
    <Select
      id={id}
      label={label}
      hideLabel={hideLabel}
      value={selectValue}
      onValueChange={handleChange}
      options={options}
      size="small"
      className={className}
      wrapperClassName={wrapperClassName}
    />
  );
}

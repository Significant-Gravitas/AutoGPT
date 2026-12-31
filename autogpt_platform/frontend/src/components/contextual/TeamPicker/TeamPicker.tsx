"use client";

import { useId } from "react";

import { Select } from "@/components/atoms/Select/Select";
import { TeamsNotLoaded } from "./TeamsNotLoaded";
import { useTeamPicker } from "./useTeamPicker";

interface Props {
  // Whether the screen offers a team: `hasTeams` from its
  // `useCreateTeamSelection`, which also checks the organization the work
  // goes to, plus any rule of the screen's own.
  hasTeams: boolean;
  // The teams this screen would offer could not be loaded: `teamsFailed` from
  // the same hook, whose `isReady` is false meanwhile.
  teamsFailed: boolean;
  value: string | null;
  onChange: (teamId: string | null) => void;
  label?: string;
  hideLabel?: boolean;
  className?: string;
  wrapperClassName?: string;
}

// Explicit team ownership picker for create flows. Lists "Organization"
// (org-home) plus the user's teams, or says that they could not be loaded.
// Renders nothing unless the screen offers a team, so a screen can't show another organization's teams by leaving out
// a check of its own.
export function TeamPicker({
  hasTeams,
  teamsFailed,
  value,
  onChange,
  label = "Team",
  hideLabel,
  className,
  wrapperClassName,
}: Props) {
  const id = useId();
  const { options, selectValue, handleChange } = useTeamPicker({
    value,
    onChange,
  });

  if (teamsFailed) return <TeamsNotLoaded />;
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

"use client";

import { useId } from "react";

import { Select } from "@/components/atoms/Select/Select";
import { useTeamPicker } from "./useTeamPicker";

interface Props {
  // Whether the screen offers a team: `hasTeams` from its
  // `useCreateTeamSelection`, which also checks the organization the work
  // goes to, plus any rule of the screen's own.
  hasTeams: boolean;
  value: string | null;
  onChange: (teamId: string | null) => void;
  label?: string;
  hideLabel?: boolean;
  className?: string;
  wrapperClassName?: string;
}

// Explicit team ownership picker for create flows. Lists "Organization"
// (org-home) plus the user's teams. Renders nothing unless the screen offers
// a team, so a screen can't show another organization's teams by leaving out
// a check of its own.
export function TeamPicker({
  hasTeams,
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

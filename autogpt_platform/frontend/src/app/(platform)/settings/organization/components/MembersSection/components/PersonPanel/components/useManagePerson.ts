"use client";

import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { flagsToRole, type OrgRole } from "../../../../../roleAccess";
import { useSaveRole } from "../../../useSaveRole";

interface Args {
  orgId: string;
  member: OrgMemberResponse;
  onRoleSaved: () => void;
}

export function useManagePerson({ orgId, member, onRoleSaved }: Args) {
  const role = flagsToRole(member);
  const [chosen, setChosen] = useState<OrgRole>(role);
  const { isSaving, saveRole } = useSaveRole({ orgId, member });

  return {
    role,
    chosen,
    isSaving,
    setChosen,
    handleSave: () => saveRole(chosen, onRoleSaved),
  };
}

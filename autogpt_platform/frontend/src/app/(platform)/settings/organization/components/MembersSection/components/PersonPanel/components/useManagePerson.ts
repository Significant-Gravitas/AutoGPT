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
  // Null until one is picked: the role can change elsewhere meanwhile.
  const [picked, setPicked] = useState<OrgRole | null>(null);
  const chosen = picked ?? role;
  const { isSaving, saveRole } = useSaveRole({ orgId, member });

  return {
    role,
    chosen,
    isSaving,
    setChosen: (choice: OrgRole) => setPicked(choice === role ? null : choice),
    handleSave: () => saveRole(chosen, onRoleSaved),
  };
}

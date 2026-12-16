import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";

// `/team?create=1` opens the create dialog, and `&role=…` opens it on that
// role: where `/raise` links land now that creating an expert is a dialog.
export function useTeamHeaderActions() {
  const [createParam, setCreateParam] = useQueryState("create", parseAsString);
  const [roleParam, setRoleParam] = useQueryState("role", parseAsString);
  const [isOpen, setIsOpen] = useState(false);
  const isOpenFromLink = createParam === "1";

  function closeCreate() {
    setIsOpen(false);
    if (createParam === null && roleParam === null) return;
    // Dropped from the address so a refresh does not reopen the dialog.
    void setCreateParam(null, { history: "replace" });
    void setRoleParam(null, { history: "replace" });
  }

  return {
    isCreateOpen: isOpen || isOpenFromLink,
    createRole: isOpenFromLink ? roleParam : null,
    openCreate: () => setIsOpen(true),
    closeCreate,
  };
}

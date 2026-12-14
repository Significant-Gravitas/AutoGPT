"use client";

import { Button } from "@/components/atoms/Button/Button";
import { CreateExpertDialog } from "@/components/organisms/CreateExpertDialog/CreateExpertDialog";
import { useTeamHeaderActions } from "./useTeamHeaderActions";

export function TeamHeaderActions() {
  const { isCreateOpen, createRole, openCreate, closeCreate } =
    useTeamHeaderActions();

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button variant="secondary" size="small" onClick={openCreate}>
        Create an Expert
      </Button>
      <Button
        as="NextLink"
        href="/marketplace#experts"
        variant="primary"
        size="small"
      >
        Hire expert
      </Button>
      <CreateExpertDialog
        open={isCreateOpen}
        onClose={closeCreate}
        initialRole={createRole}
      />
    </div>
  );
}

"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { CreateAPIKeyForm } from "./components/CreateAPIKeyForm";
import { CreateAPIKeySuccess } from "./components/CreateAPIKeySuccess";
import { useCreateAPIKeyForm } from "./useCreateAPIKeyForm";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function CreateAPIKeyDialog({ open, onOpenChange }: Props) {
  const {
    form,
    view,
    plainTextKey,
    isPending,
    handleSubmit,
    handleClose,
    teamId,
    setTeamId,
    hasTeams,
    teamsFailed,
    isReady,
  } = useCreateAPIKeyForm({ onClose: () => onOpenChange(false) });

  const isSuccess = view === "success";
  const title = isSuccess ? "Your new API key" : "Create API key";

  return (
    <Dialog
      title={title}
      styling={{ maxWidth: "34rem" }}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (next) {
            onOpenChange(true);
            return;
          }
          if (isPending) return;
          handleClose();
        },
      }}
    >
      <Dialog.Content>
        {isSuccess ? (
          <CreateAPIKeySuccess
            plainTextKey={plainTextKey}
            onClose={handleClose}
          />
        ) : (
          <CreateAPIKeyForm
            form={form}
            onSubmit={handleSubmit}
            isPending={isPending}
            teamId={teamId}
            setTeamId={setTeamId}
            hasTeams={hasTeams}
            teamsFailed={teamsFailed}
            isReady={isReady}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}

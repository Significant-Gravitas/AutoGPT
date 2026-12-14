"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { CreateExpertForm } from "./components/CreateExpertForm";
import { useCreateExpert } from "./useCreateExpert";
import {
  useCreateExpertView,
  type CreateExpertView,
} from "./useCreateExpertView";

const TITLES: Record<CreateExpertView, string> = {
  basic: "Create an Expert",
  advanced: "Create an Expert",
  workflows: "Choose workflows",
  skills: "Choose skills",
};

interface Props {
  open: boolean;
  onClose: () => void;
  /** The expert exists and their chat has opened, just before `onClose`. */
  onCreated?: () => void;
  /** A role id from a `?role=` link, to open the form on that role. */
  initialRole?: string | null;
}

export function CreateExpertDialog({
  open,
  onClose,
  onCreated,
  initialRole,
}: Props) {
  // The request and its latch live here, above the content that closing
  // unmounts, so a dialog that is creating cannot be dismissed and reopened
  // into a second request.
  const creation = useCreateExpert({ open, onHandedOver: handOver });
  const userId = useAuthStore((state) => state.user?.id);
  const { view, setView } = useCreateExpertView({ open, userId });

  function handOver() {
    onCreated?.();
    onClose();
  }

  return (
    <Dialog
      title={TITLES[view]}
      styling={{ maxWidth: "32rem" }}
      forceOpen={creation.isHeldOpen}
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next && !creation.isHeldOpen) onClose();
        },
      }}
    >
      <Dialog.Content>
        {/* What was typed belongs to the account that typed it. */}
        <CreateExpertForm
          key={userId ?? "signed-out"}
          initialRole={initialRole}
          view={view}
          onViewChange={setView}
          creation={creation}
          onCancel={onClose}
        />
      </Dialog.Content>
    </Dialog>
  );
}

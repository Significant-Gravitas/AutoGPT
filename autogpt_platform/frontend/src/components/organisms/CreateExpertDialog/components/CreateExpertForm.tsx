"use client";

import { Button } from "@/components/atoms/Button/Button";
import { BlockGridLoader } from "@/components/molecules/BlockGridLoader/BlockGridLoader";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useCreateExpertDialog } from "../useCreateExpertDialog";
import { useStageFocus } from "../useStageFocus";
import { AdvancedFields } from "./AdvancedFields";
import { BasicFields } from "./BasicFields";

const CREATING_STEPS = [
  "Saving their name, role and avatar",
  "Adding them to your team",
  "Opening your chat with them",
];

interface Props {
  initialRole?: string | null;
  onCancel: () => void;
}

export function CreateExpertForm({ initialRole, onCancel }: Props) {
  const dialog = useCreateExpertDialog({ initialRole });
  const containerRef = useStageFocus(
    dialog.isCreating ? "creating" : dialog.view,
  );

  return (
    <div ref={containerRef} className="px-1">
      {dialog.isCreating ? (
        <div tabIndex={-1} data-stage-focus="creating" className="outline-none">
          <BlockGridLoader
            title={`Creating ${dialog.trimmedName}`}
            steps={CREATING_STEPS}
            className="py-10"
          />
        </div>
      ) : (
        <form onSubmit={dialog.submit} noValidate>
          <div hidden={dialog.view !== "basic"}>
            <BasicFields dialog={dialog} />
          </div>
          {dialog.hasOpenedAdvanced ? (
            <div hidden={dialog.view !== "advanced"}>
              <AdvancedFields dialog={dialog} />
            </div>
          ) : null}
          <Dialog.Footer>
            <Button
              type="button"
              variant="secondary"
              size="small"
              onClick={onCancel}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="small"
              disabled={!dialog.canCreate}
            >
              Create expert
            </Button>
          </Dialog.Footer>
        </form>
      )}
    </div>
  );
}

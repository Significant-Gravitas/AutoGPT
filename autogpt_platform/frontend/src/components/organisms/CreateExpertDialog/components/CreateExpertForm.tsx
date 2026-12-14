"use client";

import { Button } from "@/components/atoms/Button/Button";
import { SwapFade } from "@/components/atoms/SwapFade/SwapFade";
import { BlockGridLoader } from "@/components/molecules/BlockGridLoader/BlockGridLoader";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { useCreateExpert } from "../useCreateExpert";
import { useCreateExpertDialog } from "../useCreateExpertDialog";
import type { CreateExpertView } from "../useCreateExpertView";
import { useStageFocus } from "../useStageFocus";
import { AdvancedFields } from "./AdvancedFields";
import { AttachmentPicker } from "./AttachmentField/AttachmentPicker";
import { BasicFields } from "./BasicFields";

const CREATING_STEPS = [
  "Saving their name, role and avatar",
  "Adding them to your team",
  "Opening your chat with them",
];

interface Props {
  initialRole?: string | null;
  view: CreateExpertView;
  onViewChange: (view: CreateExpertView) => void;
  creation: ReturnType<typeof useCreateExpert>;
  onCancel: () => void;
}

export function CreateExpertForm({
  initialRole,
  view,
  onViewChange,
  creation,
  onCancel,
}: Props) {
  const dialog = useCreateExpertDialog({
    initialRole,
    view,
    onViewChange,
    creation,
  });
  const isChoosing = dialog.view === "workflows" || dialog.view === "skills";
  const containerRef = useStageFocus(
    dialog.isCreating ? "creating" : dialog.view,
  );

  return (
    <div ref={containerRef} className="relative px-1">
      <SwapFade
        swapKey={dialog.isCreating ? "creating" : "form"}
        mode="popLayout"
      >
        {dialog.isCreating ? (
          <div
            tabIndex={-1}
            data-stage-focus="creating"
            className="outline-none"
          >
            <BlockGridLoader
              title={`Creating ${dialog.trimmedName}`}
              steps={CREATING_STEPS}
              className="py-10"
            />
          </div>
        ) : (
          <form onSubmit={dialog.submit} noValidate>
            <div className="relative">
              <SwapFade swapKey={dialog.view} mode="popLayout">
                <FormView dialog={dialog} />
              </SwapFade>
            </div>
            <Dialog.Footer>
              {isChoosing ? (
                <Button
                  type="button"
                  variant="primary"
                  size="small"
                  onClick={() => dialog.openView("advanced")}
                >
                  Done
                </Button>
              ) : (
                <>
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
                </>
              )}
            </Dialog.Footer>
          </form>
        )}
      </SwapFade>
    </div>
  );
}

interface FormViewProps {
  dialog: ReturnType<typeof useCreateExpertDialog>;
}

function FormView({ dialog }: FormViewProps) {
  if (dialog.view === "basic") return <BasicFields dialog={dialog} />;
  if (dialog.view === "advanced") return <AdvancedFields dialog={dialog} />;
  const isWorkflows = dialog.view === "workflows";
  return (
    <AttachmentPicker
      scope={dialog.view}
      attachments={isWorkflows ? dialog.workflows : dialog.skills}
      setAttachments={isWorkflows ? dialog.setWorkflows : dialog.setSkills}
      otherCount={isWorkflows ? dialog.skills.length : dialog.workflows.length}
      onUploadStart={dialog.beginUpload}
      onUploadSettled={dialog.endUpload}
      onBack={() => dialog.openView("advanced")}
    />
  );
}

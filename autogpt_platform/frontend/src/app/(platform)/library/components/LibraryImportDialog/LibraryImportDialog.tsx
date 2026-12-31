"use client";
import { Button } from "@/components/atoms/Button/Button";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  TabsLine,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { useLibraryUploadAgentDialog } from "../LibraryUploadAgentDialog/useLibraryUploadAgentDialog";
import AgentUploadTab from "./components/AgentUploadTab/AgentUploadTab";
import ExternalWorkflowTab from "./components/ExternalWorkflowTab/ExternalWorkflowTab";
import { useExternalWorkflowTab } from "./components/ExternalWorkflowTab/useExternalWorkflowTab";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { Upload03Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
}

export default function LibraryImportDialog({ isOpen, onOpenChange }: Props) {
  const upload = useLibraryUploadAgentDialog({
    onSuccess: handleClose,
    verb: "Imported",
  });
  const importWorkflow = useExternalWorkflowTab();
  const breakpoint = useBreakpoint();
  const isPhone = breakpoint === "base" || breakpoint === "sm";

  function handleClose() {
    onOpenChange(false);
    importWorkflow.setFileValue("");
    importWorkflow.setUrlValue("");
    upload.teamSelection.forgetCompanyWide();
  }

  return (
    <Dialog
      title="Import"
      styling={{ maxWidth: "32rem" }}
      controlled={{
        isOpen,
        set: onOpenChange,
      }}
      onClose={handleClose}
    >
      <Dialog.Trigger>
        <Button
          data-testid="import-button"
          variant={isPhone ? "secondary" : "primary"}
          className="h-[2.78rem] w-full md:w-[10rem]"
          size="small"
        >
          <Icon icon={Upload03Icon} width={18} height={18} />
          <span>Import</span>
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <TabsLine defaultValue="agent">
          <TabsLineList>
            <TabsLineTrigger value="agent">AutoGPT workflow</TabsLineTrigger>
            <TabsLineTrigger value="platform">Another platform</TabsLineTrigger>
          </TabsLineList>

          {/* Tab: Import from any platform (file upload + n8n URL) */}
          <ExternalWorkflowTab importWorkflow={importWorkflow} />

          {/* Tab: Upload AutoGPT agent JSON */}
          <AgentUploadTab upload={upload} />
        </TabsLine>
      </Dialog.Content>
    </Dialog>
  );
}

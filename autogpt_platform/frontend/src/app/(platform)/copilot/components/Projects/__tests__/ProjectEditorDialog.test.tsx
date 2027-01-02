import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it, vi } from "vitest";
import { emptyDraft } from "../helpers";
import { ProjectEditorDialog } from "../ProjectEditorDialog";

describe("ProjectEditorDialog", () => {
  it("locks draft fields while a save is pending", () => {
    render(
      <ProjectEditorDialog
        isOpen
        title="New project"
        initial={{
          ...emptyDraft("machine-1"),
          name: "Storefront",
          foldersText: "/work/app",
        }}
        machines={[
          {
            machine_id: "machine-1",
            connection_id: "connection-1",
            display_name: "Workstation",
            platform: "darwin",
            arch: "arm64",
            shim_version: "0.2.0",
            capabilities: ["files", "shell"],
          },
        ]}
        isMachineLocked={false}
        isSaving
        onOpenChange={vi.fn()}
        onSave={vi.fn()}
      />,
    );

    expect(screen.getByLabelText("Name")).toHaveProperty("disabled", true);
    expect(screen.getByLabelText("Folders")).toHaveProperty("disabled", true);
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveProperty(
      "disabled",
      false,
    );
  });
});

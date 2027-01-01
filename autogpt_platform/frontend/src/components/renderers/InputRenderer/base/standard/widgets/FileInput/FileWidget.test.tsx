import { FormRenderer } from "@/components/renderers/InputRenderer/FormRenderer";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { ReactFlowProvider } from "@xyflow/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const uploadFileDirect = vi.hoisted(() => vi.fn());
vi.mock("@/lib/direct-upload", () => ({ uploadFileDirect }));

const orgTeamState = useOrgTeamStore.getState();

beforeEach(() => {
  uploadFileDirect.mockReset();
  uploadFileDirect.mockResolvedValue({
    file_id: "file-a",
    name: "notes.txt",
    mime_type: "text/plain",
    size_bytes: 7,
  });
  useOrgTeamStore.setState({
    activeOrgID: "org-nav",
    activeTeamID: "team-nav",
    isLoaded: true,
  });
});

afterEach(() => useOrgTeamStore.setState(orgTeamState, true));

function showField(workOffReason: string | null) {
  const { container } = render(
    <ReactFlowProvider>
      <FormRenderer
        jsonSchema={{
          type: "object",
          properties: {
            notes: { title: "Notes", type: "string", format: "file" },
          },
        }}
        handleChange={() => {}}
        uiSchema={{}}
        initialValues={{}}
        formContext={{
          organizationId: "org-builder",
          teamId: "team-builder",
          workOffReason,
        }}
      />
    </ReactFlowProvider>,
  );
  return container.querySelector<HTMLInputElement>("input[type=file]")!;
}

it("puts a file where the workflow is, not where the navigation is", async () => {
  const field = showField(null);
  const file = new File(["content"], "notes.txt", { type: "text/plain" });
  fireEvent.change(field, { target: { files: [file] } });

  await waitFor(() =>
    expect(uploadFileDirect).toHaveBeenCalledWith(file, undefined, {
      organizationId: "org-builder",
      teamId: "team-builder",
    }),
  );
});

it("takes no file while work is off there", () => {
  showField("Read-only until Acme's plan is renewed");

  expect(
    screen.getByRole<HTMLButtonElement>("button", { name: "Upload Notes" })
      .disabled,
  ).toBe(true);
});

import { getListCopilotSkillsMockHandler } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import { getGetV2ListMarketplaceSkillsMockHandler200 } from "@/app/api/__generated__/endpoints/store/store.msw";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { beforeEach, expect, test, vi } from "vitest";
import { AttachmentPicker } from "../AttachmentPicker";
import { MAX_ATTACHMENTS } from "../helpers";

function renderSkillsPicker(otherCount: number) {
  return render(
    <AttachmentPicker
      scope="skills"
      attachments={[]}
      setAttachments={vi.fn()}
      otherCount={otherCount}
      onUploadStart={vi.fn()}
      onUploadSettled={vi.fn()}
      onBack={vi.fn()}
    />,
  );
}

beforeEach(() => {
  server.use(
    getGetV2ListMarketplaceSkillsMockHandler200({
      skills: [],
      pagination: {
        total_items: 0,
        total_pages: 1,
        current_page: 1,
        page_size: 8,
      },
    }),
    getListCopilotSkillsMockHandler([]),
  );
});

test("with the shared limit reached, a skill cannot be uploaded and the picker says why", async () => {
  renderSkillsPicker(MAX_ATTACHMENTS);

  const upload = screen.getByRole("button", { name: "Upload skill" });
  expect((upload as HTMLButtonElement).disabled).toBe(true);
  expect(
    (screen.getByTestId("skill-upload-input") as HTMLInputElement).disabled,
  ).toBe(true);
  expect(
    screen.getByText(
      `${MAX_ATTACHMENTS} is the most you can add. Take one off to upload another.`,
    ),
  ).toBeDefined();
  await screen.findByText(
    "No skills to choose from yet. Upload one to add it.",
  );
});

test("below the limit, a skill can be uploaded", async () => {
  renderSkillsPicker(MAX_ATTACHMENTS - 1);

  const upload = screen.getByRole("button", { name: "Upload skill" });
  expect((upload as HTMLButtonElement).disabled).toBe(false);
  expect(screen.queryByText(/is the most you can add/)).toBeNull();
  await screen.findByText(
    "No skills to choose from yet. Upload one to add it.",
  );
});

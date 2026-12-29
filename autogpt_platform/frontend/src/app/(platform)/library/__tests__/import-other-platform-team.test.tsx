import LibraryImportDialog from "@/app/(platform)/library/components/LibraryImportDialog/LibraryImportDialog";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { uploadFileDirect } from "@/lib/direct-upload";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

// Otto recreates a workflow of another platform in a new chat, which starts
// where new work goes.

const push = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", async (importActual) => ({
  ...(await importActual<typeof import("next/navigation")>()),
  useRouter: () => ({ push, replace: vi.fn() }),
  usePathname: () => "/library",
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/lib/direct-upload", () => ({
  uploadFileDirect: vi.fn(async () => ({
    file_id: "file-1",
    name: "workflow.json",
    mime_type: "application/json",
  })),
}));

function team(id: string, name: string) {
  return {
    id,
    name,
    slug: id,
    isDefault: name === "General",
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  push.mockClear();
  vi.mocked(uploadFileDirect).mockClear();
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 3,
      },
    ],
    teams: [team("team-general", "General"), team("team-design", "Design")],
    isLoaded: true,
  });
});

afterEach(() => vi.unstubAllEnvs());

async function chooseFile() {
  render(<LibraryImportDialog isOpen onOpenChange={() => {}} />);
  await userEvent.click(
    await screen.findByRole("tab", { name: "Another platform" }),
  );
  const input = document.querySelector<HTMLInputElement>(
    '[role="tabpanel"][data-state="active"] input[type="file"]',
  );
  if (!input) throw new Error("no file input");
  await userEvent.upload(
    input,
    new File(["{}"], "n8n.json", { type: "application/json" }),
  );
  return screen.getByRole("button", { name: "Import to Otto" });
}

test.each([
  { picked: null, goesTo: "team-general" },
  { picked: "team-design", goesTo: "team-design" },
])("goes to $goesTo when $picked was picked", async ({ picked, goesTo }) => {
  if (picked) setLastUsedTeam("org-1", picked);
  const button = await chooseFile();
  await waitFor(() => expect(button).toHaveProperty("disabled", false));
  await userEvent.click(button);

  await waitFor(() => expect(push).toHaveBeenCalledOnce());
  const url = new URL(push.mock.calls[0][0], "http://localhost");
  expect(url.searchParams.get("organizationId")).toBe("org-1");
  expect(url.searchParams.get("teamId")).toBe(goesTo);
  expect(vi.mocked(uploadFileDirect).mock.calls[0][2]).toEqual({
    organizationId: "org-1",
    teamId: goesTo,
  });
});

test("waits when the teams can't be loaded", async () => {
  useOrgTeamStore.setState({ teams: [] });
  const button = await chooseFile();

  expect(screen.getByText("We couldn't load your teams.")).toBeDefined();
  expect(button).toHaveProperty("disabled", true);
  expect(uploadFileDirect).not.toHaveBeenCalled();
});

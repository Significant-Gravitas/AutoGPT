import { getCreateRaisedExpertMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import {
  SidebarProvider,
  useSidebar,
} from "@/components/molecules/Sidebar/Sidebar";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { CreateExpertAction } from "../CreateExpertAction";

const { pushMock } = vi.hoisted(() => ({ pushMock: vi.fn() }));

vi.mock("@/services/experts/invalidate-experts", () => ({
  invalidateExpertRosterQueries: vi.fn(() => Promise.resolve([])),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock, replace: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

// A phone: the sidebar is a sheet over the page.
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => true }));

function PhoneSidebar() {
  const { openMobile, setOpenMobile } = useSidebar();
  return (
    <>
      <button type="button" onClick={() => setOpenMobile(true)}>
        Open sidebar
      </button>
      <p>{openMobile ? "sidebar open" : "sidebar closed"}</p>
      <CreateExpertAction />
    </>
  );
}

async function openDialogFromPhoneSidebar() {
  render(
    <SidebarProvider>
      <PhoneSidebar />
    </SidebarProvider>,
  );
  await userEvent.click(screen.getByRole("button", { name: "Open sidebar" }));
  expect(screen.getByText("sidebar open")).toBeDefined();
  await userEvent.click(
    screen.getByRole("button", { name: "Create an Expert" }),
  );
  return screen.findByLabelText("Name");
}

afterEach(() => {
  vi.clearAllMocks();
});

test("on a phone, creating an expert closes the sidebar along with the dialog", async () => {
  server.use(
    getCreateRaisedExpertMockHandler({
      expert: { id: "raised-1", name: "Nova" } as Expert,
      failed_attachments: [],
    }),
  );
  const name = await openDialogFromPhoneSidebar();

  await userEvent.type(name, "Nova");
  await userEvent.click(screen.getByRole("button", { name: "Create expert" }));

  await waitFor(() =>
    expect(pushMock).toHaveBeenCalledWith(
      "/copilot?expertId=raised-1&kickoff=1",
    ),
  );
  await waitFor(() => expect(screen.getByText("sidebar closed")).toBeDefined());
  await waitFor(() => expect(screen.queryByLabelText("Name")).toBeNull());
});

test("on a phone, cancelling the dialog leaves the sidebar open", async () => {
  await openDialogFromPhoneSidebar();

  await userEvent.click(screen.getByRole("button", { name: "Cancel" }));

  await waitFor(() => expect(screen.queryByLabelText("Name")).toBeNull());
  expect(screen.getByText("sidebar open")).toBeDefined();
  expect(pushMock).not.toHaveBeenCalled();
});

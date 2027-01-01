import {
  getGetExpertActivityMockHandler,
  getGetExpertDetachPreviewMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, it, vi } from "vitest";
import ExpertDetailPage from "../page";

const { push } = vi.hoisted(() => ({ push: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push, replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/experts/expert-maria",
  useSearchParams: () => new URLSearchParams("tab=settings"),
  useParams: () => ({ expertId: "expert-maria" }),
}));

const MARIA: Expert = {
  id: "expert-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  job_title: "Marketing Manager",
  tagline: null,
  bio: "Plans the campaigns.",
  skills: [],
  identity: "",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: "template-maria",
  is_archived: false,
  workflows: [],
};
const OWN = "/api/experts/expert-maria";

it("leaves a fired expert's page at once, and never asks for the expert again", async () => {
  let isFired = false;
  const askedSince: string[] = [];
  server.use(
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetExpertActivityMockHandler({ timezone: "UTC", days: [] }),
    getGetExpertDetachPreviewMockHandler({
      schedule_names: [],
      trigger_names: [],
    }),
    http.get(`*${OWN}`, () => HttpResponse.json(MARIA)),
  );
  // First of all: once she is fired, whatever is hers is gone.
  server.use(
    http.delete(`*${OWN}`, () => {
      isFired = true;
      return new HttpResponse(null, { status: 204 });
    }),
    http.get(/\/api\/experts\/expert-maria(\/|$)/, ({ request }) => {
      if (!isFired) return;
      askedSince.push(new URL(request.url).pathname);
      return HttpResponse.json({ detail: "Not found" }, { status: 404 });
    }),
  );
  // With the app's own retries, as in the browser.
  const queryClient = new QueryClient();
  const { unmount } = render(
    <>
      <ExpertDetailPage />
      <Toaster />
    </>,
    { queryClient },
  );
  await userEvent.click(await screen.findByTestId("expert-fire-button"));
  const confirm = await screen.findByTestId("fire-expert-confirm");
  await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));

  await userEvent.click(confirm);

  await waitFor(() => expect(push).toHaveBeenCalledWith("/experts"));
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Fire Maria?" })).toBeNull(),
  );
  expect(screen.getByText("Maria was fired")).toBeDefined();
  // Until the next page opens, this one stays as it was.
  expect(screen.getByRole("heading", { name: "Maria" })).toBeDefined();
  expect(screen.queryByText("We could not load this expert.")).toBeNull();
  expect(askedSince).toEqual([]);

  unmount();
  await waitFor(() =>
    expect(
      queryClient
        .getQueryCache()
        .getAll()
        .map(({ queryKey }) => String(queryKey[0]))
        .filter((address) => address.includes(OWN)),
    ).toEqual([]),
  );
  expect(askedSince).toEqual([]);
});

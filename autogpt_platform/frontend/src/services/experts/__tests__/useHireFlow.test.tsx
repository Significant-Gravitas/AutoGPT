import {
  getHireExpertMockHandler,
  getUpdateExpertSoulMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useHireFlow } from "@/services/experts/useHireFlow";
import { useOrgTeamStore } from "@/services/org-team/store";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  fireEvent,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import { HttpResponse, http } from "msw";
import { type ReactNode, useState } from "react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

const captureMock = vi.hoisted(() => vi.fn());
const pushMock = vi.hoisted(() => vi.fn());

vi.mock("posthog-js", () => ({ default: { capture: captureMock } }));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: pushMock,
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/marketplace",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

const mariaTemplate: Expert = {
  id: "template-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: "A senior marketing strategist.",
  skills: [],
  tagline: "Grows your brand while you sleep",
  identity: "You are Maria, a senior marketing strategist.",
  voice_preferences: "Warm, concise, and direct.",
  boundaries: "Never invent customer evidence.",
  protected_soul_rules: [],
  is_template: true,
  source_template_id: null,
  is_archived: false,
  workflows: [],
  voice_samples: [
    { label: "Punchy and bold", text: "Stop guessing what your buyers want." },
    {
      label: "Warm and story-led",
      text: "Every campaign starts with a person.",
    },
  ],
};

const hiredMaria: Expert = {
  ...mariaTemplate,
  id: "expert-maria",
  is_template: false,
  source_template_id: "template-maria",
};

interface Props {
  children: ReactNode;
}

function Wrapper({ children }: Props) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: { retry: false },
          mutations: { retry: false },
        },
      }),
  );
  return (
    <QueryClientProvider client={queryClient}>
      {children}
      <Toaster />
    </QueryClientProvider>
  );
}

function renderHireFlow(expert: Expert = mariaTemplate) {
  return renderHook(() => useHireFlow(expert), { wrapper: Wrapper });
}

function capturedEvent(name: string) {
  return captureMock.mock.calls.find((call) => call[0] === name);
}

afterEach(() => {
  vi.useRealTimers();
  useOrgTeamStore.setState({ activeOrgID: null });
});

describe("useHireFlow", () => {
  beforeEach(() => {
    captureMock.mockReset();
    pushMock.mockReset();
    server.use(
      getHireExpertMockHandler({ expert: hiredMaria }),
      getUpdateExpertSoulMockHandler(hiredMaria),
    );
  });

  test("walks hire → voice pick → saved voice and hands off to the thread", async () => {
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });
    expect(result.current.isVoicePickOpen).toBe(true);
    expect(result.current.hireResult?.expert.id).toBe("expert-maria");

    await act(async () => {
      await result.current.pickVoice({ choice: "a" });
    });

    expect(result.current.isVoicePickOpen).toBe(false);
    expect(pushMock).toHaveBeenCalledWith(
      "/copilot?expertId=expert-maria&organizationId=__personal__&teamId=__org_home__&kickoff=1",
    );
  });

  test("tells the backend where the hire came from and sends no hire event itself", async () => {
    let body: unknown;
    server.use(
      http.post("/api/proxy/api/experts", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ expert: hiredMaria, failed_preloads: [] });
      }),
    );
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });
    await act(async () => {
      result.current.skipVoice();
    });

    // The backend's `expert_hired` is the one record of the hire.
    expect(body).toEqual({
      template_id: "template-maria",
      surface: "expert_page",
    });
    expect(captureMock).not.toHaveBeenCalled();
  });

  test("skipping the voice pick still celebrates the hire", async () => {
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });
    await act(async () => {
      result.current.skipVoice();
    });

    expect(result.current.isVoicePickOpen).toBe(false);
    expect(pushMock).toHaveBeenCalledWith(
      "/copilot?expertId=expert-maria&organizationId=__personal__&teamId=__org_home__&kickoff=1",
    );
  });

  test("closes the message once its button leads to the experts", async () => {
    const { result } = renderHireFlow({ ...mariaTemplate, voice_samples: [] });
    await act(() => result.current.hire());

    fireEvent.click(await screen.findByRole("link", { name: "See experts" }));
    await waitFor(() =>
      expect(screen.queryByRole("link", { name: "See experts" })).toBeNull(),
    );
  });

  test("takes the message away once another organization is open", async () => {
    const { result } = renderHireFlow({ ...mariaTemplate, voice_samples: [] });
    await act(() => result.current.hire());

    await screen.findByRole("link", { name: "See experts" });
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-other" }));
    await waitFor(() =>
      expect(screen.queryByRole("link", { name: "See experts" })).toBeNull(),
    );
  });

  test("finishes straight away when the persona ships no writing samples", async () => {
    const { result } = renderHireFlow({ ...mariaTemplate, voice_samples: [] });

    await act(async () => {
      await result.current.hire();
    });

    expect(result.current.isVoicePickOpen).toBe(false);
    expect(pushMock).toHaveBeenCalledWith(
      "/copilot?expertId=expert-maria&organizationId=__personal__&teamId=__org_home__&kickoff=1",
    );
  });

  test("reports a dismissed voice pick as abandoned, and still celebrates", async () => {
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });
    await act(async () => {
      result.current.dismissVoicePick();
    });

    expect(capturedEvent("hire_flow_abandoned")?.[1]).toMatchObject({
      template_id: "template-maria",
      stage: "voice",
    });
    expect(pushMock).toHaveBeenCalledWith(
      "/copilot?expertId=expert-maria&organizationId=__personal__&teamId=__org_home__&kickoff=1",
    );
  });

  test("keeps the picker open when saving the voice fails", async () => {
    server.use(
      http.patch("/api/proxy/api/experts/:expertId/soul", () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });
    await act(async () => {
      await result.current.pickVoice({ choice: "a" });
    });

    expect(await screen.findByText("Couldn't save the voice")).toBeDefined();
    expect(result.current.isVoicePickOpen).toBe(true);
    expect(pushMock).not.toHaveBeenCalled();
  });

  test("says that the person has as many experts as they can have", async () => {
    server.use(
      http.post("/api/proxy/api/experts", () =>
        HttpResponse.json(
          { detail: { code: "active_expert_limit", limit: 20 } },
          { status: 409 },
        ),
      ),
    );
    const { result } = renderHireFlow();
    await act(() => result.current.hire());

    expect(await screen.findByText("Couldn't hire Maria")).toBeDefined();
    expect(
      screen.getByText(
        "You have as many experts as you can have. Fire one on the Experts page first.",
      ),
    ).toBeDefined();
  });

  test("says so and stays put when the hire itself fails", async () => {
    server.use(
      http.post("/api/proxy/api/experts", () =>
        HttpResponse.json({ detail: "boom" }, { status: 503 }),
      ),
    );
    const { result } = renderHireFlow();

    await act(async () => {
      await result.current.hire();
    });

    await waitFor(() =>
      expect(screen.getByText("Couldn't hire Maria")).toBeDefined(),
    );
    expect(result.current.isVoicePickOpen).toBe(false);
    expect(pushMock).not.toHaveBeenCalled();
  });
});

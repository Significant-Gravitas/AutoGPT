import type { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import { getListCopilotSkillsMockHandler } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import {
  getGetV1CheckIfOnboardingIsCompletedMockHandler200,
  getGetV1OnboardingStateMockHandler200,
  getGetV1OnboardingStateResponseMock200,
} from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { MANAGED_IDENTITIES } from "@/components/molecules/ExpertAvatar/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import {
  EMPTY_DRAFT,
  loadDraft,
  saveDraft,
  VOICE_SKIPPED_LABEL,
} from "../helpers";
import RaisePage from "../page";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, user: { id: "user-1" } }),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => "/raise",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
  notFound: () => {
    throw new Error("NEXT_NOT_FOUND");
  },
}));

function mockReducedMotion() {
  vi.spyOn(window, "matchMedia").mockImplementation(
    (query) =>
      ({
        matches: query.includes("prefers-reduced-motion"),
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }) as unknown as MediaQueryList,
  );
}

function generationHandlers(requests: unknown[] = []) {
  return [
    http.post(
      "*/api/internal/experts/avatars/generations",
      async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json(
          { id: "job-1", status: "pending" },
          { status: 202 },
        );
      },
    ),
    http.get("*/api/internal/experts/avatars/generations/job-1", () =>
      HttpResponse.json({
        id: "job-1",
        status: "complete",
        avatar_url: "https://cdn.test/generated.png",
      }),
    ),
  ];
}

function seedAtAvatar(category: ExpertAvatarRequestCategory) {
  saveDraft("user-1", {
    ...EMPTY_DRAFT,
    step: "avatar",
    hasStarted: true,
    category,
    color: "green-300",
    jobTitle: "Financial Analyst",
    name: "Maria",
    voiceLabel: VOICE_SKIPPED_LABEL,
  });
}

let onboardingRead = false;

async function renderRaise() {
  render(
    <>
      <RaisePage />
      <Toaster />
    </>,
  );
  await waitFor(() => expect(onboardingRead).toBe(true));
}

beforeEach(() => {
  window.sessionStorage.clear();
  mockReducedMotion();
  onboardingRead = false;

  server.use(
    getListCopilotSkillsMockHandler([]),
    getGetV1CheckIfOnboardingIsCompletedMockHandler200({
      is_completed: true,
    }),
    getGetV1OnboardingStateMockHandler200(() => {
      onboardingRead = true;
      return getGetV1OnboardingStateResponseMock200({
        userId: "user-1",
        completedSteps: ["ONBOARDING_COMPLETE"],
      });
    }),
  );
});

afterEach(() => {
  vi.clearAllMocks();
});

test("the area beat answers the color first and asks for a job title", async () => {
  const requests: unknown[] = [];
  server.use(...generationHandlers(requests));
  saveDraft("user-1", { ...EMPTY_DRAFT, hasStarted: true });
  await renderRaise();

  const categories = await screen.findByRole(
    "group",
    {
      name: "What the expert works on",
    },
    { timeout: 5000 },
  );
  await userEvent.click(
    await within(categories).findByRole("button", { name: "Finance" }),
  );

  const titles = await screen.findByRole(
    "group",
    { name: "Suggested job titles" },
    { timeout: 5000 },
  );
  expect(
    within(titles).getByRole("button", { name: "Financial Analyst" }),
  ).toBeDefined();
  expect(loadDraft("user-1")).toMatchObject({
    category: "finance",
    color: "green-300",
    step: "jobTitle",
  });
  expect(requests).toHaveLength(0);
});

test.each([
  "marketing",
  "sales",
  "finance",
  "support",
  "operations",
  "research",
  "content",
  "development",
  "general",
] as const)(
  "%s starts with a ready-made avatar without generating",
  async (category) => {
    const requests: unknown[] = [];
    server.use(...generationHandlers(requests));
    seedAtAvatar(category);
    await renderRaise();
    const confirm = await screen.findByRole("button", {
      name: "Use this avatar",
    });
    expect((confirm as HTMLButtonElement).disabled).toBe(false);
    expect(screen.queryByRole("status")).toBeNull();
    const candidates = MANAGED_IDENTITIES.filter(
      (identity) =>
        identity.visual_category === category ||
        identity.categories.includes(category),
    );
    const preview = screen
      .getByRole("img", { name: "Maria, AI Expert" })
      .getAttribute("src");
    expect(candidates.some((identity) => preview?.includes(identity.id))).toBe(
      true,
    );
    await userEvent.click(confirm);
    await waitFor(() =>
      expect(
        candidates.some(
          (identity) => identity.url === loadDraft("user-1").avatarUrl,
        ),
      ).toBe(true),
    );
    expect(requests).toHaveLength(0);
  },
);

test("regeneration uses the area picked at the start", async () => {
  const requests: unknown[] = [];
  server.use(...generationHandlers(requests));
  seedAtAvatar("finance");
  await renderRaise();

  await userEvent.click(
    await screen.findByRole("button", { name: "Regenerate" }),
  );
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toMatchObject({ category: "finance" });
});

test("the generated avatar is saved only after confirmation", async () => {
  server.use(...generationHandlers());
  seedAtAvatar("finance");
  await renderRaise();
  await userEvent.click(
    await screen.findByRole("button", { name: "Regenerate" }),
  );

  await waitFor(() =>
    expect(
      screen.getByRole("img", { name: "Maria" }).getAttribute("src"),
    ).toContain("generated.png"),
  );
  expect(loadDraft("user-1").avatarUrl).toBeNull();

  await userEvent.click(
    screen.getByRole("button", { name: "Use this avatar" }),
  );
  await waitFor(() =>
    expect(loadDraft("user-1").avatarUrl).toBe(
      "https://cdn.test/generated.png",
    ),
  );
  expect(loadDraft("user-1").color).toBe("green-300");
});

test("regenerating asks for another avatar in the same category", async () => {
  const requests: unknown[] = [];
  server.use(...generationHandlers(requests));
  seedAtAvatar("finance");
  await renderRaise();

  await userEvent.click(
    await screen.findByRole("button", { name: "Regenerate" }),
  );
  await waitFor(() => expect(requests).toHaveLength(1));
  await userEvent.click(
    await screen.findByRole("button", { name: "Regenerate" }),
  );
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]).toMatchObject({ category: "finance" });
});

test("the picker offers upload and no face-part controls", async () => {
  server.use(...generationHandlers());
  seedAtAvatar("finance");
  await renderRaise();

  expect(
    await screen.findByRole("button", { name: "Upload a picture" }),
  ).toBeDefined();
  expect(screen.queryByRole("group", { name: "Avatar catalog" })).toBeNull();
  expect(screen.queryByRole("combobox")).toBeNull();
});

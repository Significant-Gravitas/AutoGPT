import { Toaster } from "@/components/molecules/Toast/toaster";
import { render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { EMPTY_DRAFT, saveDraft, type RaiseDraft } from "../helpers";
import RaisePage from "../page";

const auth = vi.hoisted(() => ({ userId: "user-1" }));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, user: { id: auth.userId } }),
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

const PRIVATE_ABOUT = "Chases the Henderson invoices every Friday";

const UNFINISHED: RaiseDraft = {
  ...EMPTY_DRAFT,
  step: "voice",
  hasStarted: true,
  category: "marketing",
  color: "rose-300",
  jobTitle: "Marketing Manager",
  name: "Tally",
  avatarUrl: "",
  about: PRIVATE_ABOUT,
};

function raisePage() {
  return (
    <>
      <RaisePage />
      <Toaster />
    </>
  );
}

beforeEach(() => {
  window.sessionStorage.clear();
});

afterEach(() => {
  auth.userId = "user-1";
  vi.clearAllMocks();
});

test("restores an unfinished expert for the account that started it", async () => {
  saveDraft("user-1", UNFINISHED);

  render(raisePage());

  expect(
    (await screen.findAllByText(PRIVATE_ABOUT, {}, { timeout: 5000 })).length,
  ).toBeGreaterThan(0);
});

test("does not show another account's unfinished expert to the next account signing in on this tab", async () => {
  saveDraft("user-1", UNFINISHED);
  const { rerender } = render(raisePage());
  expect(await screen.findAllByText(PRIVATE_ABOUT)).not.toHaveLength(0);
  auth.userId = "user-2";

  rerender(raisePage());

  expect(
    await screen.findByRole(
      "button",
      { name: /Create Expert/ },
      { timeout: 5000 },
    ),
  ).toHaveProperty("disabled", false);
  expect(screen.queryAllByText(PRIVATE_ABOUT)).toEqual([]);
  expect(screen.queryAllByText("Tally")).toEqual([]);
  expect(window.sessionStorage.getItem("raise-expert-draft")).toBeNull();
});

test("does not restore an unfinished expert saved without an owner", async () => {
  window.sessionStorage.setItem(
    "raise-expert-draft",
    JSON.stringify(UNFINISHED),
  );

  render(raisePage());

  expect(
    await screen.findByRole(
      "button",
      { name: /Create Expert/ },
      { timeout: 5000 },
    ),
  ).toHaveProperty("disabled", false);
  expect(screen.queryAllByText(PRIVATE_ABOUT)).toEqual([]);
});

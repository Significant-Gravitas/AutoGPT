import { getGetTrialsGetTrialStatusMockHandler200 } from "@/app/api/__generated__/endpoints/trials/trials.msw";
import { TrialCard } from "@/components/organisms/TrialCard/TrialCard";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import {
  setTrialUser,
  trialResponse,
} from "@/tests/integrations/trial-fixtures";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// The backend's EMAIL_NOT_VERIFIED_DETAIL, as its 428 carries it.
const REFUSAL = {
  message: "Failed to process POST /api/credits/trial",
  detail: "Verify your email address to continue.",
  hint: "Adjust the request and retry.",
};

beforeEach(() => setTrialUser());
afterEach(() => {
  setTrialUser(null);
  vi.restoreAllMocks();
});

it("offers a new verification link when a trial needs a proven address", async () => {
  const resent = vi.fn();
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(
      trialResponse({ eligible: true, active: false, status: null }),
    ),
    http.post("*/api/credits/trial", () =>
      HttpResponse.json(REFUSAL, { status: 428 }),
    ),
    http.post("*/api/auth/send-verification-email", async ({ request }) => {
      resent(await request.json());
      return HttpResponse.json({ status: true });
    }),
  );

  render(<TrialCard />);
  fireEvent.click(
    await screen.findByRole("button", { name: /start 7-day trial/i }),
  );

  const resend = await screen.findByRole("button", {
    name: "Resend verification email",
  });
  expect(screen.getByText(REFUSAL.detail)).toBeDefined();

  fireEvent.click(resend);
  await waitFor(() =>
    expect(resent).toHaveBeenCalledWith(
      expect.objectContaining({ email: "trial-user@example.com" }),
    ),
  );
  // One per minute, as on the sign-up screen.
  await screen.findByRole("button", {
    name: /Resend verification email \(\d+s\)/,
  });
});

it.each([
  { what: "a rate-limited resend", answer: () => rejection(429) },
  { what: "a refused resend", answer: () => rejection(500) },
  { what: "a resend the network drops", answer: () => HttpResponse.error() },
])("$what leaves the button ready for another try", async ({ answer }) => {
  const asked = vi.fn();
  server.use(
    getGetTrialsGetTrialStatusMockHandler200(
      trialResponse({ eligible: true, active: false, status: null }),
    ),
    http.post("*/api/credits/trial", () =>
      HttpResponse.json(REFUSAL, { status: 428 }),
    ),
    http.post("*/api/auth/send-verification-email", () => {
      asked();
      return answer();
    }),
  );

  render(<TrialCard />);
  fireEvent.click(
    await screen.findByRole("button", { name: /start 7-day trial/i }),
  );
  fireEvent.click(
    await screen.findByRole("button", { name: "Resend verification email" }),
  );

  await waitFor(() => expect(asked).toHaveBeenCalled());
  // No cooldown: nothing was sent, so the next attempt waits on nothing. The
  // name would read "Resend verification email (60s)" and this would throw.
  await waitFor(() => {
    const button = screen.getByRole<HTMLButtonElement>("button", {
      name: "Resend verification email",
    });
    expect(button.disabled).toBe(false);
  });
});

function rejection(status: number) {
  return HttpResponse.json({ message: "no" }, { status });
}

import CreditsPage from "@/app/(platform)/profile/(user)/credits/page";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

const useCreditsMock = vi.hoisted(() => vi.fn());
const refundTopUp = vi.hoisted(() => vi.fn());

vi.mock("@/hooks/useCredits", () => ({ default: useCreditsMock }));
vi.mock("@/lib/autogpt-server-api/context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/lib/autogpt-server-api/context")>();
  return { ...actual, useBackendAPI: () => ({ fulfillCheckout: vi.fn() }) };
});
vi.mock("next/navigation", () => ({
  usePathname: () => "/settings/credits",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/app/api/__generated__/endpoints/chat/chat", () => ({
  useGetV2GetCopilotUsage: () => ({ data: null, isSuccess: false }),
}));
vi.mock(
  "@/app/(platform)/profile/(user)/credits/components/SubscriptionTierSection/SubscriptionTierSection",
  () => ({ SubscriptionTierSection: () => null }),
);
// The modal picks the transaction and the reason; what this test drives is
// what the page does with the answer.
vi.mock("@/app/(platform)/profile/(user)/credits/RefundModal", () => ({
  RefundModal: ({
    refundCredits,
  }: {
    refundCredits: (key: string, reason: string) => Promise<void>;
  }) => (
    <button
      onClick={() => refundCredits("pi_1", "a reason at least twenty chars")}
    >
      confirm refund
    </button>
  ),
}));

beforeEach(() => {
  useAuthStore.setState({
    user: { id: "user-a", email: "user-a@example.com" } as User,
  });
  useCreditsMock.mockReturnValue({
    requestTopUp: vi.fn(),
    autoTopUpConfig: null,
    updateAutoTopUpConfig: vi.fn(),
    transactionHistory: { transactions: [], next_transaction_time: null },
    fetchTransactionHistory: vi.fn(),
    formatCredits: vi.fn(() => "$1.00"),
    refundTopUp,
    refundRequests: [],
  });
});

afterEach(() => {
  useAuthStore.setState({ user: null });
  vi.clearAllMocks();
});

test("a refund refused for want of a verified address offers a fresh link", async () => {
  // The backend's 428, as the generated client throws it.
  refundTopUp.mockRejectedValue(
    Object.assign(new Error("Verify your email address to continue."), {
      status: 428,
      response: { detail: "Verify your email address to continue." },
    }),
  );
  render(<CreditsPage />);

  await userEvent.click(screen.getByRole("button", { name: "confirm refund" }));

  // Beside the button the next attempt starts from, because the modal closes.
  const notice = await screen.findByRole("alert");
  expect(notice.textContent).toContain("Verify your email address to continue");
  expect(
    screen.getByRole("button", { name: "Resend verification email" }),
  ).toBeDefined();
});

test("a refund refused for any other reason leaves the notice off", async () => {
  refundTopUp.mockRejectedValue(new Error("Stripe said no"));
  render(<CreditsPage />);

  await userEvent.click(screen.getByRole("button", { name: "confirm refund" }));

  expect(
    screen.queryByRole("button", { name: "Resend verification email" }),
  ).toBeNull();
});

test("a retry that fails for another reason takes the notice away", async () => {
  // Refused, verified in between, then refused by the payment provider.
  refundTopUp
    .mockRejectedValueOnce(
      Object.assign(new Error("Verify your email address to continue."), {
        status: 428,
        response: { detail: "Verify your email address to continue." },
      }),
    )
    .mockRejectedValueOnce(new Error("Stripe said no"));
  render(<CreditsPage />);
  const confirm = screen.getByRole("button", { name: "confirm refund" });

  await userEvent.click(confirm);
  await screen.findByRole("button", { name: "Resend verification email" });
  await userEvent.click(confirm);

  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Resend verification email" }),
    ).toBeNull(),
  );
});

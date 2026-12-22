import { renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { environment } from "@/services/environment";

const mocks = vi.hoisted(() => ({
  usageRefetch: vi.fn(),
  trialRefetch: vi.fn(),
  subscriptionRefetch: vi.fn(),
  billingRefetch: vi.fn(),
  payment: {
    isPaymentEnabled: false,
    isResolved: true,
    isError: true,
  },
}));

vi.mock(
  "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage",
  () => ({
    useCopilotUsage: () => ({
      data: {
        tier: "PRO",
        daily: { percent_used: 10, resets_at: "2099-10-07T00:00:00Z" },
      },
      isLoading: false,
      isError: false,
      refetch: mocks.usageRefetch,
    }),
  }),
);
vi.mock("@/services/trials/useTrialStatus", () => ({
  useTrialStatus: () => ({
    data: undefined,
    isLoading: false,
    isError: false,
    refetch: mocks.trialRefetch,
  }),
}));
vi.mock("@/app/api/__generated__/endpoints/credits/credits", () => ({
  useGetSubscriptionStatus: () => ({
    data: { tier: "PRO" },
    refetch: mocks.subscriptionRefetch,
  }),
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({
    ...mocks.payment,
    refetch: mocks.billingRefetch,
  }),
}));

import { useUsageExperience } from "../useUsageExperience";

beforeEach(() => {
  mocks.usageRefetch.mockResolvedValue({});
  mocks.trialRefetch.mockResolvedValue({});
  mocks.subscriptionRefetch.mockResolvedValue({});
  mocks.billingRefetch.mockRejectedValue(new Error("billing unavailable"));
  mocks.payment.isPaymentEnabled = false;
  mocks.payment.isResolved = true;
  mocks.payment.isError = true;
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe("useUsageExperience", () => {
  it("treats the hosted platform as billing-on while the payment setting is unknown", () => {
    vi.spyOn(environment, "isCloud").mockReturnValue(true);
    const { result } = renderHook(() => useUsageExperience());
    expect(result.current.isBillingEnabled).toBe(true);
    expect(result.current.isBillingUnknown).toBe(false);
    expect(result.current.isBillingError).toBe(false);
  });

  it("keeps a failed billing refetch from rejecting the usage refresh", async () => {
    vi.spyOn(environment, "isCloud").mockReturnValue(false);
    const { result } = renderHook(() => useUsageExperience());
    expect(result.current.isBillingError).toBe(true);

    await expect(result.current.retry(true)).resolves.toBeDefined();
    expect(mocks.usageRefetch).toHaveBeenCalledWith({ throwOnError: true });
    expect(mocks.billingRefetch).toHaveBeenCalledWith({ throwOnError: false });
  });
});

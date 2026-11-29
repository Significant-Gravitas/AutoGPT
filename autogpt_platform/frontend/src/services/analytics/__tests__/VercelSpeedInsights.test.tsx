import { REDACTED } from "@/lib/sentry-url-redaction";
import { render } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { VercelSpeedInsights } from "../VercelSpeedInsights";

const speedInsights = vi.hoisted(() => vi.fn((_props: unknown) => null));
const consent = vi.hoisted(() => ({ analytics: true }));

vi.mock("@vercel/speed-insights/next", () => ({
  SpeedInsights: speedInsights,
}));
vi.mock("@/services/consent/useConsent", () => ({
  useConsent: () => consent,
}));

interface Props {
  beforeSend: (vital: { type: "vital"; url: string }) => unknown;
}

describe("VercelSpeedInsights", () => {
  beforeEach(() => {
    speedInsights.mockClear();
    consent.analytics = true;
  });

  it("reports a page's vitals with the secrets its URL carries masked", () => {
    render(<VercelSpeedInsights />);

    const { beforeSend } = speedInsights.mock.calls[0][0] as Props;
    expect(
      beforeSend({
        type: "vital",
        url: "https://platform.agpt.co/reset-password?token=r-1&tab=2",
      }),
    ).toEqual({
      type: "vital",
      url: `https://platform.agpt.co/reset-password?token=${REDACTED}&tab=2`,
    });
  });

  it("reports nothing without analytics consent", () => {
    consent.analytics = false;

    render(<VercelSpeedInsights />);

    expect(speedInsights).not.toHaveBeenCalled();
  });
});

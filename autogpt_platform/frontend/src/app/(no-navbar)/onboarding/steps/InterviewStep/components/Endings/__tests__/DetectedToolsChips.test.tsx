import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { posthog } = vi.hoisted(() => ({
  posthog: {
    __loaded: true,
    is_capturing: () => true,
    capture: vi.fn((event: string) => ({ event })),
  },
}));
vi.mock("posthog-js", () => ({ default: posthog }));

import { SidePanel } from "../components/SidePanel";

const DETECTED_TOOLS_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/detected-tools";
const DISMISS_TOOL_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/detected-tools/:slug/dismiss";

beforeEach(() => {
  posthog.capture.mockReset();
});

describe("SidePanel — pre-paywall detected tools", () => {
  it("shows read-only inbox chips with no connect actions and persists dismissal", async () => {
    const dismissedSlugs: string[] = [];

    server.use(
      http.get(DETECTED_TOOLS_URL, () =>
        HttpResponse.json({
          ready: true,
          mail_provider: "google",
          tools: [
            {
              slug: "linear",
              display_name: "Linear",
              provider_id: "linear",
              confidence: "high",
              category: "pm",
            },
            {
              slug: "notion",
              display_name: "Notion",
              provider_id: "mcp_notion",
              confidence: "high",
              category: "docs",
            },
          ],
        }),
      ),
      http.post(DISMISS_TOOL_URL, ({ params }) => {
        dismissedSlugs.push(String(params.slug));
        return HttpResponse.json({ dismissed: true });
      }),
    );

    render(
      <SidePanel
        state="live"
        details={null}
        readAt={null}
        isLeaving={false}
        onConfirm={vi.fn()}
      />,
    );

    expect(await screen.findByText("Spotted in your Gmail")).toBeDefined();
    expect(screen.getByText("Linear")).toBeDefined();
    expect(screen.getByText("Notion")).toBeDefined();
    expect(screen.queryByRole("button", { name: /connect/i })).toBeNull();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Remove Linear" }));

    expect(screen.queryByText("Linear")).toBeNull();
    expect(screen.getByText("Notion")).toBeDefined();
    await waitFor(() => expect(dismissedSlugs).toEqual(["linear"]));
    expect(posthog.capture).toHaveBeenCalledWith("detected_tool_dismissed", {
      mail_provider: "google",
      surface: "interview_panel",
      remaining_count: 1,
    });
  });

  it("brings a chip back when its dismissal isn't saved, so it can be removed again", async () => {
    let attempts = 0;
    let reads = 0;
    const linear = {
      slug: "linear",
      display_name: "Linear",
      provider_id: "linear",
      confidence: "high",
      category: "pm",
    };
    const notion = {
      slug: "notion",
      display_name: "Notion",
      provider_id: "mcp_notion",
      confidence: "high",
      category: "docs",
    };

    server.use(
      // Only a saved dismissal reads the list again. That read still names
      // Linear, so the panel's own dismissal is all that keeps its chip
      // hidden, and it adds Notion, which shows the read has landed.
      http.get(DETECTED_TOOLS_URL, () => {
        reads += 1;
        return HttpResponse.json({
          ready: true,
          mail_provider: "google",
          tools: reads === 1 ? [linear] : [linear, notion],
        });
      }),
      http.post(DISMISS_TOOL_URL, () => {
        attempts += 1;
        if (attempts === 1) {
          return HttpResponse.json({ detail: "unavailable" }, { status: 503 });
        }
        return HttpResponse.json({ dismissed: true, slug: "linear" });
      }),
    );

    render(
      <SidePanel
        state="live"
        details={null}
        readAt={null}
        isLeaving={false}
        onConfirm={vi.fn()}
      />,
    );

    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Remove Linear" }),
    );
    await waitFor(() => expect(attempts).toBe(1));
    await user.click(
      await screen.findByRole("button", { name: "Remove Linear" }),
    );

    await waitFor(() => expect(attempts).toBe(2));
    expect(await screen.findByText("Notion")).toBeDefined();
    expect(screen.queryByText("Linear")).toBeNull();
  });
});

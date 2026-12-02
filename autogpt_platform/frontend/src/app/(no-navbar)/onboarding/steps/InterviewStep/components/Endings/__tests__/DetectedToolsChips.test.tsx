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
  "http://localhost:3000/api/proxy/api/onboarding/brain-dump/detected-tools";
const DISMISS_TOOL_URL =
  "http://localhost:3000/api/proxy/api/onboarding/brain-dump/detected-tools/:slug/dismiss";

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
      tool_slug: "linear",
      mail_provider: "google",
      surface: "interview_panel",
      remaining_count: 1,
    });
  });
});

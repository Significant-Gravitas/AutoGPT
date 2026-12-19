import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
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

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn() }),
  useToastOnFail: () => () => {},
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: () => false,
  };
});

import { ConnectToolsPanel } from "../ConnectToolsPanel";

const PROVIDERS_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/providers";
const CREDENTIALS_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/credentials";
const RECOMMENDED_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/recommended-providers";
const DETECTED_TOOLS_URL =
  "http://localhost:3000/api/proxy/api/internal/onboarding/brain-dump/detected-tools";
const CREATE_CREDENTIALS_URL =
  "http://localhost:3000/api/proxy/api/internal/integrations/:provider/credentials";

const REGISTRY = [
  {
    name: "github",
    display_name: "GitHub",
    description: "Code host",
    supported_auth_types: ["oauth2", "api_key"],
  },
  {
    name: "linear",
    display_name: "Linear",
    description: "Issue tracker",
    supported_auth_types: ["api_key"],
  },
];

beforeEach(() => {
  posthog.capture.mockReset();
});

function capturedProperties(eventName: string) {
  const call = posthog.capture.mock.calls.find(
    (args) => args[0] === eventName,
  ) as unknown[] | undefined;
  return call?.[1] as Record<string, unknown> | undefined;
}

describe("ConnectToolsPanel — inbox chips and PostHog tracking", () => {
  it("shows inbox chips alongside conversation picks and tracks connects through completion", async () => {
    const onNext = vi.fn();
    let credentials: Array<{
      id: string;
      provider: string;
      type: string;
      title: string;
      scopes: null;
      username: null;
    }> = [];

    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json(credentials)),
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
          ],
        }),
      ),
      http.get(RECOMMENDED_URL, () =>
        HttpResponse.json({
          ready: true,
          providers: [
            {
              provider: "github",
              reason: "Pull requests you mentioned",
              source: "conversation",
            },
            {
              provider: "linear",
              reason: "Spotted in your inbox",
              source: "inbox",
            },
          ],
        }),
      ),
      http.post(CREATE_CREDENTIALS_URL, async ({ params }) => {
        const provider = String(params.provider);
        const created = {
          id: `cred-${provider}`,
          provider,
          type: "api_key",
          title: "Linear key",
          scopes: null,
          username: null,
        };
        credentials = [...credentials, created];
        return HttpResponse.json(created, { status: 201 });
      }),
    );

    render(
      <ConnectToolsPanel
        onBack={vi.fn()}
        onNext={onNext}
        surface="onboarding_step"
        backLabel="Skip for now"
        nextLabel="Continue"
      />,
    );

    expect(
      await screen.findByText("Recommended from our conversation"),
    ).toBeDefined();
    expect(await screen.findByText("Also found in your Gmail")).toBeDefined();

    await waitFor(() =>
      expect(posthog.capture).toHaveBeenCalledWith(
        "connect_tools_shown",
        expect.objectContaining({
          surface: "onboarding_step",
          conversation_pick_count: 1,
          inbox_pick_count: 1,
          already_connected_count: 0,
          mail_provider: "google",
        }),
      ),
    );

    const user = userEvent.setup();
    const inboxChips = screen.getByRole("list", {
      name: "Tools found in your Gmail",
    });
    await user.click(
      within(inboxChips).getByRole("button", { name: "Linear" }),
    );

    // A tool an inbox chip offered was read from the mailbox: never named.
    const selected = capturedProperties("connect_tools_provider_selected");
    expect(selected).toEqual(
      expect.objectContaining({
        surface: "onboarding_step",
        origin: "inbox_chip",
        is_mcp: false,
        already_connected: false,
      }),
    );
    expect(selected).not.toHaveProperty("provider_id");
    expect(selected).not.toHaveProperty("service_id");

    await user.click(await screen.findByRole("button", { name: /^API Key/ }));
    await user.type(await screen.findByLabelText("Name"), "Linear key");
    await user.type(
      screen.getByLabelText("API key", { selector: "input" }),
      "lin_api_secret",
    );
    await user.click(screen.getByRole("button", { name: "Continue" }));

    expect(await screen.findByText("1 connected")).toBeDefined();
    const connected = capturedProperties("connect_tools_connected");
    expect(connected).toEqual(
      expect.objectContaining({
        surface: "onboarding_step",
        origin: "inbox_chip",
        auth_method: "api_key",
        is_mcp: false,
        connected_count_in_session: 1,
      }),
    );
    expect(connected).not.toHaveProperty("provider_id");
    expect(connected).not.toHaveProperty("service_id");

    await user.click(screen.getByRole("button", { name: "Continue" }));
    expect(onNext).toHaveBeenCalledOnce();
    expect(posthog.capture).toHaveBeenCalledWith(
      "connect_tools_completed",
      expect.objectContaining({
        surface: "onboarding_step",
        action: "continue",
        connected_count_in_session: 1,
        connected_from_inbox_count: 1,
        connected_from_conversation_count: 0,
        connected_providers: [],
        inbox_pick_count: 1,
        conversation_pick_count: 1,
      }),
    );
  });

  it("promotes inbox tools to the primary grid when no conversation picks exist", async () => {
    server.use(
      http.get(PROVIDERS_URL, () => HttpResponse.json(REGISTRY)),
      http.get(CREDENTIALS_URL, () => HttpResponse.json([])),
      http.get(DETECTED_TOOLS_URL, () =>
        HttpResponse.json({
          ready: true,
          mail_provider: "microsoft",
          tools: [
            {
              slug: "linear",
              display_name: "Linear",
              provider_id: "linear",
              confidence: "high",
              category: "pm",
            },
          ],
        }),
      ),
      http.get(RECOMMENDED_URL, () =>
        HttpResponse.json({
          ready: true,
          providers: [
            {
              provider: "linear",
              reason: "Spotted in your inbox",
              source: "inbox",
            },
          ],
        }),
      ),
    );

    render(<ConnectToolsPanel onBack={vi.fn()} onNext={vi.fn()} />);

    expect(await screen.findByText("Found in your Outlook")).toBeDefined();
    expect(screen.queryByText("Recommended from our conversation")).toBeNull();
    expect(screen.queryByText("Popular places to start")).toBeNull();
  });
});

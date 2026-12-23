import type { AIConnectionOffer } from "@/app/api/__generated__/models/aIConnectionOffer";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { act, render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { memo } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ChatUsageOrganizationContext } from "../../../../ChatUsageOrganizationContext";
import {
  ChatConnectionProvider,
  useOpenChatConnection,
} from "../../../../ChatConnectionContext";
import { useCopilotUIStore } from "../../../../store";
import { ConnectionPicker } from "../ConnectionPicker/ConnectionPicker";
import {
  deploymentOffer,
  mockMaxUpgrade,
  openPicker,
} from "./maxUpgradeFixtures";

const PERSONAL_LOCK = "A Max plan or higher is required for Advanced.";
const TEAM_LOCK =
  "This organization's plan doesn't include Advanced. Ask its owner about adding it.";

function offerLocked(reason: string | null): AIConnectionOffer {
  const offer = deploymentOffer();
  return {
    ...offer,
    tiers: offer.tiers.map((tier) =>
      tier.tier === "advanced"
        ? { ...tier, selectable: !reason, lock_reason: reason }
        : tier,
    ),
  };
}

function open(organization: typeof ACME) {
  useOrgTeamStore.setState({
    activeOrgID: organization.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
}

beforeEach(() => {
  window.localStorage.clear();
  useCopilotUIStore.setState({
    copilotLlmAuth: null,
    copilotLlmModel: "standard",
  });
  server.use(
    http.get("*/api/chat/connections", ({ request }) =>
      HttpResponse.json({
        offers: [
          offerLocked(
            request.headers.get("X-Org-Id") === ACME.id ? TEAM_LOCK : null,
          ),
        ],
      }),
    ),
  );
});

afterEach(() => {
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
});

it("asks again when the organization changes, and in a team names its plan, not a personal one", async () => {
  open(PERSONAL);
  render(<ConnectionPicker />);
  await openPicker();
  const own = await screen.findByRole("radio", { name: /^Advanced/ });
  expect(own.getAttribute("aria-disabled")).toBeNull();

  act(() => open(ACME));
  await openPicker();

  expect(await screen.findByText(TEAM_LOCK)).toBeDefined();
  const inTeam = screen.getByRole("radio", { name: /^Advanced/ });
  expect(inTeam.getAttribute("aria-disabled")).toBe("true");
  expect(screen.queryByText(PERSONAL_LOCK)).toBeNull();
  expect(screen.queryByRole("link", { name: "See plans" })).toBeNull();
  expect(screen.queryByRole("link", { name: "Upgrade to Max" })).toBeNull();

  act(() => open(PERSONAL));

  const back = await screen.findByRole("radio", { name: /^Advanced/ });
  expect(back.getAttribute("aria-disabled")).toBeNull();
  expect(screen.queryByText(TEAM_LOCK)).toBeNull();
});

it("falls back to Balanced in the team only, keeping the person's Advanced for their own chats", async () => {
  useCopilotUIStore.getState().setCopilotLlmModel("advanced");
  open(ACME);
  render(<ConnectionPicker />);

  expect(
    await screen.findByRole("button", { name: /^Model tier Balanced/ }),
  ).toBeDefined();
  await openPicker();
  await userEvent.click(
    await screen.findByRole("radio", { name: /^Balanced/ }),
  );

  act(() => open(PERSONAL));

  expect(
    await screen.findByRole("button", {
      name: /^Model tier Advanced/,
      hidden: true,
    }),
  ).toBeDefined();
  expect(window.localStorage.getItem("copilot-model")).toBe("advanced");
});

it("goes by the lock of the connection the open chat runs on, not the one picked for new chats", async () => {
  const chatGPT: AIConnectionOffer = {
    ...offerLocked(null),
    offer_id: "codex:cred-1",
    auth_provider: "codex",
    provider_family: "openai",
    display_name: "ChatGPT",
    auth_method: "chatgpt_oauth",
    credential_id: "cred-1",
    is_default: false,
  };
  mockMaxUpgrade([offerLocked(TEAM_LOCK), chatGPT]);
  useCopilotUIStore.getState().setCopilotLlmModel("advanced");
  open(ACME);

  const { rerender } = render(
    <ChatConnectionProvider authProvider="codex" credentialId="cred-1">
      <ConnectionPicker connectionLocked />
    </ChatConnectionProvider>,
  );
  expect(
    await screen.findByRole("button", { name: /^Model tier Advanced/ }),
  ).toBeDefined();

  rerender(
    <ChatConnectionProvider authProvider="platform" credentialId={null}>
      <ConnectionPicker connectionLocked />
    </ChatConnectionProvider>,
  );
  expect(
    await screen.findByRole("button", { name: /^Model tier Balanced/ }),
  ).toBeDefined();
});

it("shows the ChatGPT account the open chat runs on when there are several", async () => {
  const account = (credentialID: string, name: string): AIConnectionOffer => ({
    ...offerLocked(null),
    offer_id: `codex:${credentialID}`,
    auth_provider: "codex",
    provider_family: "openai",
    display_name: name,
    auth_method: "chatgpt_oauth",
    credential_id: credentialID,
    is_default: false,
  });
  mockMaxUpgrade([
    offerLocked(null),
    account("cred-1", "Work account"),
    account("cred-2", "Home account"),
  ]);
  open(PERSONAL);

  render(
    <ChatConnectionProvider authProvider="codex" credentialId="cred-2">
      <ConnectionPicker />
    </ChatConnectionProvider>,
  );

  expect(
    await screen.findByRole("button", { name: /^Runs on Home account/ }),
  ).toBeDefined();
});

it("goes by the organization the chat runs in, as for an expert hired in another one than is open", async () => {
  open(PERSONAL);
  render(
    <ChatUsageOrganizationContext value={ACME.id}>
      <ConnectionPicker />
    </ChatUsageOrganizationContext>,
  );
  await openPicker();

  expect(await screen.findByText(TEAM_LOCK)).toBeDefined();
  expect(screen.queryByRole("link", { name: "Upgrade to Max" })).toBeNull();
});

it("doesn't re-render the composer when the page around it does", () => {
  const Reader = memo(function Reader() {
    renders();
    return <p>{useOpenChatConnection().credentialId}</p>;
  });
  const renders = vi.fn();
  function Page() {
    return (
      <ChatConnectionProvider authProvider="codex" credentialId="cred-1">
        <Reader />
      </ChatConnectionProvider>
    );
  }

  const { rerender } = render(<Page />);
  rerender(<Page />);

  expect(screen.getByText("cred-1")).toBeDefined();
  expect(renders).toHaveBeenCalledTimes(1);
});

import {
  getGetExperimentalGetSessionExecutorMockHandler200,
  getPostExperimentalSetSessionComputerUseConsentMockHandler200,
} from "@/app/api/__generated__/endpoints/copilot/copilot.msw";
import type { ComputerUseStands } from "@/app/api/__generated__/models/computerUseStands";
import type { ExecutorStatus } from "@/app/api/__generated__/models/executorStatus";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { useState } from "react";
import { beforeEach, expect, test } from "vitest";
import { LocalPCComputerUseConsent } from "../../LocalPCComputerUseConsent/LocalPCComputerUseConsent";
import { LocalPCBadge } from "../LocalPCBadge";

const SESSION_ID = "11111111-1111-4111-8111-111111111111";
const CONSENT_URL =
  "http://localhost:3000/api/proxy/api/copilot/sessions/:sessionId/executor/consent";

const CONNECTED: ExecutorStatus = {
  kind: "shim",
  platform: "windows",
  machine_id: "machine-1",
  computer_use_consent: "approved",
  computer_use_driver: "cua-driver 0.38.0",
  computer_use_tools: ["click", "get_window_state"],
};

function serve(stands: ComputerUseStands | null, status = CONNECTED) {
  server.use(
    getGetExperimentalGetSessionExecutorMockHandler200({
      ...status,
      computer_use_stands: stands,
    }),
  );
}

// The chat's header, as the page puts its two parts together.
function Header({ expertName }: { expertName?: string }) {
  const [isReopened, setIsReopened] = useState(false);
  return (
    <>
      <LocalPCBadge
        sessionID={SESSION_ID}
        expertName={expertName}
        onAllowComputerUse={() => setIsReopened(true)}
      />
      <LocalPCComputerUseConsent
        sessionID={SESSION_ID}
        isReopened={isReopened}
        onReopenedDone={() => setIsReopened(false)}
      />
      <Toaster />
    </>
  );
}

async function openDetails(expertName?: string) {
  const user = userEvent.setup();
  render(<Header expertName={expertName} />);
  await user.click(
    await screen.findByRole("button", {
      name: /^local pc (connected|disconnected)/i,
    }),
  );
  return user;
}

beforeEach(() => {
  server.use(
    getGetFeatureFlagsMockHandler({
      flags: { [Flag.LOCAL_PC_EXECUTOR]: true },
      configured: true,
    }),
  );
});

test.each<[ComputerUseStands, string, boolean]>([
  [{ how: "asks" }, "Maya asks first.", false],
  [
    { how: "asks", reach: "expert" },
    "Maya asks first, except for actions you allowed before.",
    true,
  ],
  [{ how: "allowed", reach: "chat" }, "Allowed in this chat.", true],
  [
    { how: "allowed", reach: "expert" },
    "Allowed in every chat with Maya on this computer.",
    true,
  ],
  [
    { how: "allowed", reach: "team" },
    "Allowed in every chat on this computer.",
    true,
  ],
  [
    { how: "judged", reach: "chat" },
    "Otto decides when to ask, in this chat.",
    true,
  ],
  [
    { how: "judged", reach: "expert" },
    "Otto decides when to ask, in every chat with Maya on this computer.",
    true,
  ],
  [
    { how: "unsupervised", reach: "team" },
    "This chat is Unsupervised, so Maya doesn't ask.",
    false,
  ],
])("says how computer use goes: %o", async (stands, line, canStop) => {
  serve(stands);

  await openDetails("Maya");

  expect(await screen.findByText(line)).toBeDefined();
  expect(screen.queryByRole("button", { name: "Stop allowing" }) !== null).toBe(
    canStop,
  );
  expect(screen.queryByRole("button", { name: "Allow…" })).toBeNull();
});

test("calls Otto by his name in his own chats", async () => {
  serve({ how: "allowed", reach: "expert" });

  await openDetails();

  expect(
    await screen.findByText(
      "Allowed in every chat with Otto on this computer.",
    ),
  ).toBeDefined();
});

test("says nothing where the computer offers no computer use", async () => {
  serve(null);

  await openDetails();

  expect(await screen.findByText(/files and commands route/i)).toBeDefined();
  expect(screen.queryByText("Computer use")).toBeNull();
});

test("stops it, and says that a running action finishes first", async () => {
  const stopped: string[] = [];
  serve({ how: "allowed", reach: "expert" });
  server.use(
    http.delete(CONSENT_URL, ({ params }) => {
      stopped.push(String(params.sessionId));
      serve({ how: "asks" });
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  const line = await screen.findByText("Otto asks first.");
  expect(stopped).toEqual([SESSION_ID]);
  expect(
    await screen.findByText(
      "An action that is already running finishes first.",
    ),
  ).toBeDefined();
  expect(screen.queryByRole("button", { name: "Stop allowing" })).toBeNull();
  // The button took the focus with it; the line that says so has it now.
  expect(line.parentElement).toBe(document.activeElement);
});

test("stops it while the computer is off", async () => {
  serve(
    { how: "allowed", reach: "chat" },
    { kind: "none", computer_use_consent: "pending" },
  );
  server.use(
    http.delete(CONSENT_URL, () => {
      serve(null, { kind: "none", computer_use_consent: "pending" });
      return new HttpResponse(null, { status: 204 });
    }),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  await waitFor(() => expect(screen.queryByText("Computer use")).toBeNull());
});

test("says that it is still allowed when it could not be stopped", async () => {
  serve({ how: "allowed", reach: "chat" });
  server.use(
    http.delete(CONSENT_URL, () => new HttpResponse(null, { status: 503 })),
  );
  const user = await openDetails();

  await user.click(
    await screen.findByRole("button", { name: "Stop allowing" }),
  );

  expect(
    await screen.findByText("It is still allowed. Try again."),
  ).toBeDefined();
  expect(screen.getByText("Allowed in this chat.")).toBeDefined();
  expect(screen.getByRole("button", { name: "Stop allowing" })).toBeDefined();
});

test("after a no to the pop-up, opens it again to allow", async () => {
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    getPostExperimentalSetSessionComputerUseConsentMockHandler200(() => {
      serve({ how: "allowed", reach: "chat" });
      return { computer_use_consent: "approved" };
    }),
  );
  const user = await openDetails();
  expect(await screen.findByText("Not allowed in this chat.")).toBeDefined();
  expect(screen.queryByRole("dialog", { name: /requesting/i })).toBeNull();

  await user.click(screen.getByRole("button", { name: "Allow…" }));
  await user.click(
    await screen.findByRole("button", { name: "Allow for this session" }),
  );

  await waitFor(() =>
    expect(
      screen.queryByRole("button", { name: "Allow for this session" }),
    ).toBeNull(),
  );
  await user.click(
    screen.getByRole("button", { name: /^local pc connected/i }),
  );
  expect(await screen.findByText("Allowed in this chat.")).toBeDefined();

  // Stopped once more, it does not open by itself.
  server.use(
    http.delete(CONSENT_URL, () => {
      serve(
        { how: "refused" },
        { ...CONNECTED, computer_use_consent: "denied" },
      );
      return new HttpResponse(null, { status: 204 });
    }),
  );
  await user.click(screen.getByRole("button", { name: "Stop allowing" }));
  expect(await screen.findByText("Not allowed in this chat.")).toBeDefined();
  expect(
    screen.queryByRole("button", { name: "Allow for this session" }),
  ).toBeNull();
});

test("a second no to the pop-up closes it and is not sent again", async () => {
  let answers = 0;
  serve({ how: "refused" }, { ...CONNECTED, computer_use_consent: "denied" });
  server.use(
    getPostExperimentalSetSessionComputerUseConsentMockHandler200(() => {
      answers += 1;
      return { computer_use_consent: "denied" };
    }),
  );
  const user = await openDetails();
  await user.click(await screen.findByRole("button", { name: "Allow…" }));

  await user.click(
    await screen.findByRole("button", { name: "Not this time" }),
  );

  await waitFor(() =>
    expect(screen.queryByRole("button", { name: "Not this time" })).toBeNull(),
  );
  expect(answers).toBe(0);
});

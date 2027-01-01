import { http, HttpResponse } from "msw";
import type { ChangeEvent } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { useSaveSecretDialog } from "@/app/(platform)/copilot/components/ChatInput/components/SaveSecretDialog/useSaveSecretDialog";
import { CopilotTenantScopeProvider } from "@/app/(platform)/copilot/CopilotTenantScopeContext";
import { useOAuthApps } from "@/app/(platform)/profile/(user)/oauth-apps/components/useOAuthApps";
import { useProfilePage } from "@/app/(platform)/settings/profile/useProfilePage";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { useEditAgentForm } from "@/components/contextual/EditAgentModal/components/useEditAgentForm";
import { useThumbnailImages } from "@/components/contextual/PublishAgentModal/components/AgentInfoStep/components/useThumbnailImages";
import { useAgentInfoStep } from "@/components/contextual/PublishAgentModal/components/AgentInfoStep/useAgentInfoStep";
import { useDeviceAuthConnect } from "@/components/contextual/DeviceAuth/useDeviceAuthConnect";
import { useInlineConnectForm } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/ConnectMethodView/useInlineConnectForm";
import { useApiKeyConnectForm } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useApiKeyConnectForm";
import { useOAuthConnect } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/useOAuthConnect";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";

// A request goes to one organization, and another one is open by the time it is
// refused. The message speaks of the one that refused. A workflow's listing stays
// with the workflow's organization, also when another one is opened before sending.

vi.mock("@/lib/oauth-popup", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: () => null,
}));

vi.mock("@/lib/auth/actions", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token", error: null }),
}));

const ACME = "org-acme";
const HOME = "org-me";
const ACME_REFUSES = "Acme's plan was canceled. Its owner can start one.";
const CHOOSE_YOUR_OWN = "Choose one for your personal account to continue.";
const PICTURE = new File(["x"], "a.png", { type: "image/png" });

const PUBLISHED = {
  agent_id: "graph-1",
  title: "Invoice chaser",
  subheader: "Chases what is late",
  slug: "invoice-chaser",
  thumbnailSrc: "https://cdn.test/a.png",
  youtubeLink: "",
  category: "productivity",
  description: "Chases what is late.",
};

const EDITED = {
  title: "Invoice chaser",
  subheader: "Chases what is late",
  youtubeLink: "",
  category: "productivity",
  description: "Chases what is late.",
  changes_summary: "Shorter",
  agentOutputDemo: "",
};

function usePublish(organizationId: string | null) {
  const { handleSubmit } = useAgentInfoStep({
    onBack: vi.fn(),
    onSuccess: vi.fn(),
    selectedAgentId: "graph-1",
    selectedAgentVersion: 1,
    selectedAgentOrganizationId: organizationId,
    initialData: PUBLISHED as never,
  });
  return () => handleSubmit();
}

function useEdit(organizationId: string | null) {
  const { handleFormSubmit } = useEditAgentForm({
    submission: {
      store_listing_version_id: "version-1",
      graph_id: "graph-1",
      organization_id: organizationId,
      team_id: null,
      image_urls: ["https://cdn.test/a.png"],
    } as never,
    onSuccess: vi.fn(),
    onClose: vi.fn(),
  });
  return () => handleFormSubmit(EDITED);
}

const NO_IMAGES: string[] = [];
const ignore = () => {};

function useImages(organizationId: string | null) {
  return useThumbnailImages({
    agentId: "graph-1",
    organizationId,
    teamId: null,
    onImagesChange: ignore,
    initialImages: NO_IMAGES,
  });
}

function useAddImage(organizationId: string | null) {
  const { handleFileChange } = useImages(organizationId);
  const event = { target: { files: [PICTURE] } };
  return () =>
    handleFileChange(event as unknown as ChangeEvent<HTMLInputElement>);
}

function useDrawImage(organizationId: string | null) {
  return useImages(organizationId).handleGenerateImage;
}

function usePhoto() {
  const { uploadAvatar } = useProfilePage();
  return () => uploadAvatar(PICTURE);
}

function useLogo() {
  const { handleUploadLogo } = useOAuthApps();
  return () => handleUploadLogo("app-1", PICTURE);
}

function useSecret() {
  return useSaveSecretDialog({
    secret: {
      provider: "openai",
      service: "OpenAI",
      noun: "key",
      value: "made-up",
    },
    onSaved: vi.fn(),
  }).save;
}

function useSignIn() {
  return useOAuthConnect({ provider: "github", onSuccess: vi.fn() }).connect;
}

function useSignInByCode() {
  return useDeviceAuthConnect({ provider: "stripe_link", onSuccess: vi.fn() })
    .connect;
}

function useKey() {
  const { handleSubmit } = useApiKeyConnectForm({
    provider: "openai",
    onSuccess: vi.fn(),
  });
  return () =>
    handleSubmit({ title: "Ours", apiKey: "made-up", expiresAt: "" });
}

function useLoginForm() {
  const { submit } = useInlineConnectForm({
    provider: "smtp",
    successTitle: "Saved",
    failureTitle: "Not saved",
    onSuccess: vi.fn(),
  });
  return () => submit({ provider: "smtp", type: "user_password" } as never);
}

type UseAction = (organizationId: string | null) => () => unknown;

const LISTING: [string, UseAction, string, string][] = [
  ["publishing", usePublish, "/api/store/submissions", "Publishing needs"],
  ["editing", useEdit, "/api/store/submissions/:id", "Publishing needs"],
  [
    "adding an image",
    useAddImage,
    "/api/store/submissions/media",
    "Uploading images needs",
  ],
  [
    "drawing an image",
    useDrawImage,
    "/api/store/submissions/generate_image",
    "Generating an image needs",
  ],
];

const WHERE_IT_STARTS: typeof LISTING = [
  [
    "a photo",
    usePhoto,
    "/api/store/submissions/media",
    "Uploading a photo needs",
  ],
  [
    "a logo",
    useLogo,
    "/api/oauth/apps/:id/logo/upload",
    "Uploading a logo needs",
  ],
  [
    "a secret",
    useSecret,
    "/api/integrations/:provider/credentials",
    "Saving a connection needs",
  ],
  [
    "a sign-in",
    useSignIn,
    "/api/integrations/:provider/login",
    "Connecting a service needs",
  ],
  [
    "a sign-in by code",
    useSignInByCode,
    "/api/integrations/:provider/device-auth/initiate",
    "Connecting a service needs",
  ],
  [
    "a key",
    useKey,
    "/api/integrations/:provider/credentials",
    "Connecting a service needs",
  ],
  [
    "a username and password",
    useLoginForm,
    "/api/integrations/:provider/credentials",
    "Connecting a service needs",
  ],
];

interface PressProps {
  useAction: UseAction;
  organizationId: string | null;
}

function Press({ useAction, organizationId }: PressProps) {
  const action = useAction(organizationId);
  // Until it is known that this install bills, no plans are offered to anybody.
  const isBillingEnabled = useIsBillingEnabled();
  return isBillingEnabled ? (
    <button onClick={() => void action()}>Go</button>
  ) : null;
}

/** Refuses what is sent there, once the person has opened `next`. Returns what
 *  is called with the organization it was sent to. */
function refuseAfterOpening(next: string, path: string) {
  const sentTo = vi.fn();
  server.use(
    http.all(`*${path}`, ({ request }) => {
      if (request.method === "GET" && !path.endsWith("/login"))
        return HttpResponse.json([]);
      sentTo(request.headers.get("X-Org-Id"));
      useOrgTeamStore.setState({ activeOrgID: next });
      return HttpResponse.json({ detail: ACME_REFUSES }, { status: 402 });
    }),
  );
  return sentTo;
}

beforeEach(() => {
  openCompany();
  const [acme] = useOrgTeamStore.getState().orgs;
  const home = { ...acme, id: HOME, name: "Sam", isPersonal: true };
  useOrgTeamStore.setState({ orgs: [acme, home], personalOrgID: HOME });
  server.use(getGetPlatformConfigMockHandler({ payment_enabled: true }));
});

afterEach(leaveCompany);

async function refuse(
  [, useAction, path, title]: (typeof LISTING)[number],
  openBefore: string,
) {
  const sentTo = refuseAfterOpening(HOME, path);
  render(
    <>
      <Press useAction={useAction} organizationId={ACME} />
      <Toaster />
    </>,
  );
  const go = await screen.findByRole("button", { name: "Go" });
  act(() => useOrgTeamStore.setState({ activeOrgID: openBefore }));
  fireEvent.click(go);

  expect(
    await screen.findByText(new RegExp(`^${title} an active plan`)),
  ).toBeDefined();
  expect(sentTo.mock.calls).toEqual([[ACME]]);
  expect(screen.getByText(/^Acme('s plan| needs)/)).toBeDefined();
  expect(screen.queryByText(/^Choose one/)).toBeNull();
  expect(screen.queryByText("See plans")).toBeNull();
}

it.each(LISTING)(
  "%s: goes to the workflow's company, and speaks of it, with one's own place open since",
  (...place) => refuse(place, HOME),
);

it.each(WHERE_IT_STARTS)(
  "%s: speaks of the company it was sent in, with one's own place open by then",
  (...place) => refuse(place, ACME),
);

it("offers a plan for one's own place, with a company open by then", async () => {
  const sentTo = refuseAfterOpening(ACME, "/api/store/submissions/:id");
  useOrgTeamStore.setState({ activeOrgID: HOME });
  render(
    <>
      <Press useAction={useEdit} organizationId={null} />
      <Toaster />
    </>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Go" }));

  expect(await screen.findByText(CHOOSE_YOUR_OWN)).toBeDefined();
  expect(screen.getByText("See plans")).toBeDefined();
  expect(sentTo.mock.calls).toEqual([[null]]);
  expect(screen.queryByText(ACME_REFUSES)).toBeNull();
});

it("saves a secret in the chat's organization, not in the one that is open", async () => {
  const sentTo = refuseAfterOpening(
    HOME,
    "/api/integrations/:provider/credentials",
  );
  useOrgTeamStore.setState({ activeOrgID: HOME });
  render(
    <CopilotTenantScopeProvider organizationId={ACME} teamId={null}>
      <Press useAction={useSecret} organizationId={null} />
      <Toaster />
    </CopilotTenantScopeProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Go" }));

  expect(await screen.findByText(ACME_REFUSES)).toBeDefined();
  expect(sentTo.mock.calls).toEqual([[ACME]]);
});

it("saves a secret of a chat in one's own place there, with a company open", async () => {
  const sentTo = refuseAfterOpening(
    ACME,
    "/api/integrations/:provider/credentials",
  );
  render(
    <CopilotTenantScopeProvider organizationId={null} teamId={null}>
      <Press useAction={useSecret} organizationId={null} />
      <Toaster />
    </CopilotTenantScopeProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Go" }));

  expect(await screen.findByText(CHOOSE_YOUR_OWN)).toBeDefined();
  expect(screen.getByText("See plans")).toBeDefined();
  expect(sentTo.mock.calls).toEqual([[null]]);
});

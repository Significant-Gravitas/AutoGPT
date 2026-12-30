import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  configureCookiebot,
  installCookiebot,
  removeCookiebot,
} from "@/tests/integrations/cookiebot";
import {
  installGtagShim,
  removeGtagShim,
} from "@/tests/integrations/gtag-shim";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { type CaptureResult, PostHog } from "posthog-js";
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import { SetupAnalytics } from "../index";
import { GooglePageTitle } from "../GooglePageTitle";
import { reportPlainPageTitle } from "../page-title";

vi.mock("next/script", () => ({
  default: ({
    id,
    dangerouslySetInnerHTML: inline,
  }: {
    id?: string;
    dangerouslySetInnerHTML?: { __html?: string };
  }) => <div data-testid={id} data-inline={inline?.__html} />,
}));

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
  });
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  useOrgTeamStore.setState({
    activeOrgID: null,
    personalOrgID: null,
    orgs: [],
  });
  removeGtagShim();
  removeCookiebot();
  vi.unstubAllEnvs();
});

async function openPage(page: string) {
  const view = render(<OrganizationTabTitle page={page} />);
  await waitFor(() =>
    expect(document.title).toBe(`${page} · Acme – AutoGPT Platform`),
  );
  return view;
}

test("Google's tag starts with the page's title, without the organization's name", async () => {
  configureCookiebot();
  installCookiebot();
  await openPage("Workflows");
  render(<SetupAnalytics host="platform.agpt.co" ga={{ gaId: "G-TEST" }} />);
  const script = screen.getByTestId("_custom-ga-init").dataset.inline!;
  const commands: unknown[][] = [];
  vi.stubGlobal("dataLayer", {
    push: (command: IArguments) => commands.push(Array.from(command)),
  });

  new Function(script)();
  vi.unstubAllGlobals();

  // Before the config, which sends the first page view.
  expect(commands.map(([name]) => name).slice(0, 3)).toEqual([
    "js",
    "set",
    "config",
  ]);
  expect(commands[1]).toEqual([
    "set",
    { page_title: "Workflows – AutoGPT Platform" },
  ]);
  expect(JSON.stringify(commands)).not.toContain("Acme");
});

test("Google's tag follows the title from page to page, still without the name", async () => {
  const commands = installGtagShim();
  const view = await openPage("Workflows");
  render(<GooglePageTitle />);
  view.rerender(<OrganizationTabTitle page="Files" />);

  await waitFor(() =>
    expect(commands).toEqual([
      ["set", { page_title: "Workflows – AutoGPT Platform" }],
      ["set", { page_title: "Files – AutoGPT Platform" }],
    ]),
  );
});

// The real posthog-js, which puts the tab's title on a page view by itself.
test("PostHog's page views have the page's title without the name", async () => {
  await openPage("Workflows");
  const sent: CaptureResult[] = [];
  const client = new PostHog();
  const listen = vi.spyOn(window, "addEventListener");
  onTestFinished(async () => {
    await client.shutdown();
    // Not part of shutting down: its idle timer, and what it listens to.
    client.sessionManager?.destroy();
    for (const listener of listen.mock.calls) {
      window.removeEventListener(...listener);
    }
    listen.mockRestore();
  });
  client.init("phc_test", {
    api_host: "https://posthog.test",
    persistence: "memory",
    autocapture: false,
    capture_pageview: false,
    capture_pageleave: false,
    disable_session_recording: true,
    disable_surveys: true,
    disable_external_dependency_loading: true,
    advanced_disable_flags: true,
    opt_out_useragent_filter: true,
    before_send: [
      reportPlainPageTitle,
      (event) => {
        if (event) sent.push(event);
        return null;
      },
    ],
  });

  client.capture("$pageview", { $current_url: window.location.href });
  client.capture("$pageleave");

  expect(sent.map(({ event }) => event)).toEqual(["$pageview", "$pageleave"]);
  expect(sent[0].properties.title).toBe("Workflows – AutoGPT Platform");
  expect(JSON.stringify(sent)).not.toContain("Acme");
});

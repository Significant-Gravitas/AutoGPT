import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { tabTitle } from "@/tests/integrations/tab-title";
import { render, waitFor } from "@/tests/integrations/test-utils";
import { type CaptureResult, PostHog } from "posthog-js";
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";

beforeEach(() => {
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
});

async function openPage(page: string) {
  const view = render(<OrganizationTabTitle page={page} />);
  await waitFor(() =>
    expect(tabTitle()).toBe(`${page} · Acme – AutoGPT Platform`),
  );
  return view;
}

// Google's tags read it at each page view and each conversion.
test("a script that asks for the page's title doesn't get the organization's name, and the tab shows it", async () => {
  const view = await openPage("Workflows");
  expect(document.title).toBe("Workflows – AutoGPT Platform");

  view.rerender(<OrganizationTabTitle page="Files" />);
  expect(tabTitle()).toBe("Files · Acme – AutoGPT Platform");
  expect(document.title).toBe("Files – AutoGPT Platform");
});

test("a page that names no organization has one title for both, however it is set", async () => {
  useOrgTeamStore.setState({ activeOrgID: PERSONAL.id });
  render(<OrganizationTabTitle page="Workflows" otherwise="Library" />);
  await waitFor(() => expect(tabTitle()).toBe("Library – AutoGPT Platform"));
  expect(document.title).toBe("Library – AutoGPT Platform");

  document.title = "Memory – AutoGPT Platform";
  expect(tabTitle()).toBe("Memory – AutoGPT Platform");
  expect(document.title).toBe("Memory – AutoGPT Platform");
});

test("a title written over one with a name is what a script then gets", async () => {
  await openPage("Workflows");
  document.title = "Memory – AutoGPT Platform";

  expect(tabTitle()).toBe("Memory – AutoGPT Platform");
  expect(document.title).toBe("Memory – AutoGPT Platform");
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

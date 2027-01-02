import { http, HttpResponse } from "msw";
import { useContext } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { DESIGN, ORG_ID } from "@/app/(platform)/teams/__tests__/fixtures";
import { GOOGLE } from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { RunPlaceProvider } from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import { server } from "@/mocks/mock-server";
import CredentialsProvider, {
  CredentialsProvidersContext,
} from "@/providers/agent-credentials/credentials-provider";
import { render, screen } from "@/tests/integrations/test-utils";

import { GoogleDrivePicker } from "../GoogleDrivePicker";

const DRIVE = "https://www.googleapis.com/auth/drive.file";
const CHOOSE = "Choose file(s) from Google Drive";
const MINE = {
  id: "mine-1",
  provider: "google",
  type: "oauth2",
  title: GRACE.email,
  username: GRACE.email,
  scopes: [DRIVE],
};

beforeEach(() => signInAs(GRACE));
afterEach(signOut);

/** Says when the team's connections have come to the pickers beside it. */
function TeamsAreHere() {
  const google = useContext(CredentialsProvidersContext)?.google;
  return google?.savedCredentials.some(({ id }) => id === GOOGLE.id) ? (
    <p>The team has Google</p>
  ) : null;
}

function openPicker(
  mine: unknown[],
  shared: () => Promise<Response> = async () =>
    HttpResponse.json([{ ...GOOGLE, scopes: [DRIVE] }]),
) {
  serveTeam();
  server.use(
    http.get("*/api/integrations/providers", () =>
      HttpResponse.json([{ name: "google", description: "Google" }]),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json(mine)),
    http.get("*/api/integrations/shared-credentials", shared),
  );
  render(
    <CredentialsProvider>
      <RunPlaceProvider organizationID={ORG_ID} teamID={DESIGN.id}>
        <TeamsAreHere />
        <GoogleDrivePicker
          scopes={[DRIVE]}
          onPicked={vi.fn()}
          onCanceled={vi.fn()}
          onError={vi.fn()}
        />
      </RunPlaceProvider>
    </CredentialsProvider>,
  );
}

// The server opens Drive with the person's own sign-in only.
it("asks for the person's own Google where only the team has one", async () => {
  openPicker([]);
  await screen.findByText("The team has Google");
  expect(
    await screen.findByRole("button", { name: /^(Add|Connect|Sign in)/ }),
  ).toBeDefined();
  expect(screen.queryByRole("button", { name: CHOOSE })).toBeNull();
  expect(screen.queryByText(/design@acme\.test/)).toBeNull();
  expect(screen.queryByText(/hasn't connected it/)).toBeNull();
});

it("opens the person's own, without a choice beside it", async () => {
  openPicker([MINE]);
  await screen.findByText("The team has Google");
  expect(await screen.findByRole("button", { name: CHOOSE })).toBeDefined();
  expect(screen.getAllByRole("button")).toHaveLength(1);
});

it("doesn't wait for the team's, which it never uses", async () => {
  let answer = () => {};
  const held = new Promise<void>((resolve) => {
    answer = resolve;
  });
  openPicker([MINE], async () => {
    await held;
    return HttpResponse.json([]);
  });
  try {
    expect(await screen.findByRole("button", { name: CHOOSE })).toBeDefined();
  } finally {
    answer();
  }
});

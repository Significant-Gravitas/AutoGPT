import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { putV2RecordCredentialPicksForThisChat } from "@/app/api/__generated__/endpoints/chat/chat";
import { useOrgTeamStore } from "@/services/org-team/store";
import { buildCredentialSelections, reportCredentialPicks } from "../helpers";
import type { CredentialField } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/helpers";

vi.mock("@/app/api/__generated__/endpoints/chat/chat", () => ({
  putV2RecordCredentialPicksForThisChat: vi.fn(),
}));

const record = vi.mocked(putV2RecordCredentialPicksForThisChat);

const picked = {
  credentials: { id: "cred-personal", provider: "github" },
  linear_credentials: { id: "cred-linear", provider: "linear" },
  unfilled: undefined,
  half_filled: { provider: "slack" },
};

describe("buildCredentialSelections", () => {
  it("maps each chosen credential to its provider and skips unfilled fields", () => {
    expect(buildCredentialSelections(picked)).toEqual({
      github: "cred-personal",
      linear: "cred-linear",
    });
  });

  it("keeps separate picks for HTTP hosts", () => {
    const fields: CredentialField[] = [
      [
        "linear",
        {
          credentials_provider: ["http"],
          credentials_types: ["host_scoped"],
          discriminator_values: ["https://api.linear.app/graphql"],
        },
      ],
      [
        "github",
        {
          credentials_provider: ["http"],
          credentials_types: ["host_scoped"],
          discriminator_values: ["https://api.github.com/repos"],
        },
      ],
    ];
    expect(
      buildCredentialSelections(
        {
          linear: { id: "linear-work", provider: "http" },
          github: { id: "github-personal", provider: "http" },
        },
        fields,
      ),
    ).toEqual({
      "http:api.linear.app": "linear-work",
      "http:api.github.com": "github-personal",
    });
  });
});

describe("reportCredentialPicks", () => {
  beforeEach(() => record.mockReset());
  afterEach(() => {
    vi.restoreAllMocks();
    useOrgTeamStore.setState({ activeOrgID: null, activeTeamID: null });
  });

  it("tells the backend which accounts were chosen for this chat", async () => {
    await reportCredentialPicks("session-1", picked);

    expect(record).toHaveBeenCalledWith(
      "session-1",
      { selections: { github: "cred-personal", linear: "cred-linear" } },
      expect.anything(),
    );
  });

  it("stays quiet when there is no session or nothing was chosen", async () => {
    await reportCredentialPicks(null, picked);
    await reportCredentialPicks("session-1", { unfilled: undefined });

    expect(record).not.toHaveBeenCalled();
  });

  it("does not block the reply when recording fails", async () => {
    // With nothing recorded the backend asks again instead of guessing.
    record.mockRejectedValueOnce(new Error("network"));

    await expect(
      reportCredentialPicks("session-1", picked),
    ).resolves.toBeUndefined();
  });

  it("saves a chat's picks for one provider one at a time, in the order they were made", async () => {
    const firstSave = Promise.withResolvers<never>();
    record.mockReturnValueOnce(firstSave.promise);

    const saves = [pick("chat-in-order", "a"), pick("chat-in-order", "b")];
    try {
      await vi.waitFor(() => expect(savedAccounts()).toEqual(["a"]));
      // Another chat's save doesn't wait for this one's.
      await pick("another-chat", "c");
      expect(savedAccounts()).toEqual(["a", "c"]);
    } finally {
      // A failed save doesn't hold back the next one either.
      firstSave.reject(new Error("network"));
      await Promise.all(saves);
    }

    expect(savedAccounts()).toEqual(["a", "c", "b"]);
  });

  it("doesn't hold a pick behind a slow save for another provider", async () => {
    const slowSave = Promise.withResolvers<never>();
    record.mockReturnValueOnce(slowSave.promise);

    const slow = pick("chat-two-providers", "github-a");
    const both = reportCredentialPicks("chat-two-providers", {
      github: { id: "github-b", provider: "github" },
      linear: { id: "linear-b", provider: "linear" },
    });
    try {
      await reportCredentialPicks("chat-two-providers", {
        slack: { id: "slack-a", provider: "slack" },
      });
      // The one that names GitHub too still waits its turn there.
      expect(savedAccounts()).toEqual(["github-a", undefined]);
    } finally {
      slowSave.reject(new Error("network"));
      await Promise.all([slow, both]);
    }

    expect(record.mock.calls.map(([, picks]) => picks.selections)).toEqual([
      { github: "github-a" },
      { slack: "slack-a" },
      { github: "github-b", linear: "linear-b" },
    ]);
  });

  it.each([
    [
      "the organization it was made in",
      { activeOrgID: "org-1", activeTeamID: "team-1" },
      { "X-Org-Id": "org-1", "X-Team-Id": "team-1" },
    ],
    [
      "the organization's home when no team was open",
      { activeOrgID: "org-1", activeTeamID: null },
      { "X-Org-Id": "org-1", "X-Team-Id": "" },
    ],
    [
      "the person's own space when no organization was open",
      { activeOrgID: null, activeTeamID: null },
      { "X-Org-Id": "", "X-Team-Id": "" },
    ],
  ])("sends a waiting pick to %s", async (_place, open, headers) => {
    const firstSave = Promise.withResolvers<never>();
    record.mockReturnValueOnce(firstSave.promise);
    useOrgTeamStore.setState(open);

    const saves = [pick("chat-left-open", "a"), pick("chat-left-open", "b")];
    // The person opens another organization while the second pick waits.
    useOrgTeamStore.setState({ activeOrgID: "org-2", activeTeamID: "team-2" });
    firstSave.reject(new Error("network"));
    await Promise.all(saves);

    expect(record.mock.calls.map(([, , options]) => options?.headers)).toEqual([
      headers,
      headers,
    ]);
  });
});

function pick(sessionID: string, account: string) {
  return reportCredentialPicks(sessionID, {
    credentials: { id: account, provider: "github" },
  });
}

function savedAccounts() {
  return record.mock.calls.map(([, picks]) => picks.selections.github);
}

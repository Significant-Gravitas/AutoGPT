import { describe, expect, it } from "vitest";

import {
  findSavedCredentialByProviderAndType,
  findSavedUserCredentialByProviderAndType,
} from "../helpers";
import {
  getBoundStepChoice,
  getStepCredentialChoice,
} from "../node-credentials";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";

describe("saved keys and shared overrides", () => {
  const mail = {
    id: "mail",
    provider: "google",
    type: "oauth2",
    scopes: ["mail"],
  } as const;
  const calendar = { ...mail, id: "calendar", scopes: ["calendar"] };
  const shared = { ...mail, id: "shared", scopes: ["mail", "calendar"] };
  const field = {
    credentials_provider: ["google"],
    credentials_types: ["oauth2"],
    credentials_scopes: ["mail", "calendar"],
  };
  const providers = {
    google: { savedCredentials: [mail, calendar, shared] },
  } as unknown as CredentialsProvidersContextType;

  it("rejects swapped grants, even when their combined scopes cover the field", () => {
    expect(
      getBoundStepChoice(
        field,
        [
          {
            required: true,
            credential: calendar,
            credentials_scopes: ["mail"],
          },
          {
            required: true,
            credential: mail,
            credentials_scopes: ["calendar"],
          },
        ],
        providers,
      ),
    ).toBe("incomplete");
  });

  it("keeps aggregate restrictions on shared overrides and older bindings", () => {
    expect(getStepCredentialChoice(field, [mail], providers)).toBeUndefined();
    expect(getStepCredentialChoice(field, [shared], providers)).toEqual(shared);
    expect(
      getBoundStepChoice(
        field,
        [
          { required: true, credential: mail },
          { required: true, credential: calendar },
        ],
        providers,
      ),
    ).toBe("incomplete");
  });

  it("allows an explicit empty scope list without weakening other steps", () => {
    const limited = { ...field, credentials_scopes: ["calendar"] };
    expect(
      getBoundStepChoice(
        limited,
        [
          { required: true, credential: mail, credentials_scopes: [] },
          {
            required: true,
            credential: calendar,
            credentials_scopes: ["calendar"],
          },
        ],
        providers,
      ),
    ).toBe("per-step");
  });

  it("leaves an optional step's own key to it, and checks that key", () => {
    // The run sends no shared key, so each step runs on its own.
    expect(
      getBoundStepChoice(
        field,
        [
          { required: true, credential: shared },
          { required: false, credential: shared },
          { required: false },
        ],
        providers,
      ),
    ).toBe("per-step");
    // A deleted key on the optional step would fail the run.
    expect(
      getBoundStepChoice(
        field,
        [
          { required: true, credential: shared },
          { required: false, credential: { ...shared, id: "deleted" } },
        ],
        providers,
      ),
    ).toBe("incomplete");
  });

  it("rejects a platform key on the refusing step even when another step accepts it", () => {
    const platform = {
      id: "system",
      provider: "exa",
      type: "api_key",
      is_system: true,
    } as const;
    const own = { ...platform, id: "own", is_system: false };
    const exa = {
      exa: { savedCredentials: [platform, own] },
    } as unknown as CredentialsProvidersContextType;
    const restricted = {
      credentials_provider: ["exa"],
      refuses_platform_credentials: true,
    };
    expect(
      getBoundStepChoice(
        restricted,
        [
          {
            required: true,
            credential: own,
            refuses_platform_credentials: false,
          },
          {
            required: true,
            credential: platform,
            refuses_platform_credentials: true,
          },
        ],
        exa,
      ),
    ).toBe("incomplete");
    expect(
      getStepCredentialChoice(restricted, [platform], exa),
    ).toBeUndefined();
  });
});

function providersWithHost(host: string) {
  return {
    http: {
      savedCredentials: [
        { id: "cred-1", provider: "http", type: "host_scoped", host },
      ],
    },
  } as never;
}

function findFor(host: string, url: string) {
  return findSavedUserCredentialByProviderAndType(
    ["http"],
    ["host_scoped"],
    undefined,
    providersWithHost(host),
    [url],
  );
}

describe("findSavedUserCredentialByProviderAndType, host-scoped matching", () => {
  it("offers a credential whose host names the URL's non-default port", () => {
    expect(
      findFor("api.example.com:8443", "https://api.example.com:8443/v1")?.id,
    ).toBe("cred-1");
    expect(
      findFor("api.example.com:8443", "HTTPS://api.example.com:8443/v1")?.id,
    ).toBe("cred-1");
  });

  // The backend refuses a request port outside 80/443 unless the credential
  // names it, so offering either of these would save headers that never send.
  it("does not offer one whose port disagrees with the URL", () => {
    expect(
      findFor("api.example.com", "https://api.example.com:8443/v1"),
    ).toBeUndefined();
    expect(
      findFor("api.example.com:8443", "https://api.example.com/v1"),
    ).toBeUndefined();
  });

  it("still matches when neither names a port", () => {
    expect(findFor("api.example.com", "https://api.example.com/v1")?.id).toBe(
      "cred-1",
    );
    expect(
      findFor("api.example.com", "https://api.example.com:443/v1")?.id,
    ).toBe("cred-1");
  });
});

describe.each([
  ["with the platform's keys", findSavedCredentialByProviderAndType],
  ["without the platform's keys", findSavedUserCredentialByProviderAndType],
])("the key a field of two services starts on, %s", (_, find) => {
  const key = (id: string, owner_type?: "TEAM" | "ORG") => ({
    id,
    type: "api_key",
    owner_type,
  });
  const start = (first: unknown[], second: unknown[]) =>
    find(["first", "second"], ["api_key"], undefined, {
      first: { savedCredentials: first },
      second: { savedCredentials: second },
    } as unknown as CredentialsProvidersContextType)?.id;

  it("is the person's own for the second before the team's for the first", () => {
    expect(start([key("team", "TEAM")], [key("mine")])).toBe("mine");
  });

  it("is the team's without one of the person's own", () => {
    expect(start([], [key("team", "TEAM")])).toBe("team");
  });

  it("is none where two of the others' fit", () => {
    expect(start([key("team", "TEAM"), key("all", "ORG")], [])).toBeUndefined();
  });
});

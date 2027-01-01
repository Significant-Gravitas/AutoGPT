import { afterEach, describe, expect, it, vi } from "vitest";
import type { BlockIOCredentialsSubSchema } from "@/lib/autogpt-server-api";
import {
  credentialNotApplicable,
  credentialRequiredForSelection,
  getCredentialProviderFromSchema,
  toDisplayName,
} from "../helpers";

// Otto's shape: one provider, but a discriminator whose `platform` value
// is deliberately unmapped because that transport needs no credential.
const autopilotSchema: BlockIOCredentialsSubSchema = {
  type: "object",
  properties: {},
  credentials_provider: ["codex"],
  credentials_types: ["oauth2"],
  discriminator: "transport",
  discriminator_mapping: { codex_app_server: "codex" },
  credential_free_discriminator_values: ["platform"],
};

// A plain single-provider field with no discriminator at all.
const githubSchema: BlockIOCredentialsSubSchema = {
  type: "object",
  properties: {},
  credentials_provider: ["github"],
  credentials_types: ["api_key"],
};

describe("getCredentialProviderFromSchema", () => {
  afterEach(() => vi.restoreAllMocks());

  const multiProviderSchema: BlockIOCredentialsSubSchema = {
    type: "object",
    properties: {},
    credentials_provider: ["openai", "anthropic"],
    credentials_types: ["api_key"],
    discriminator: "model",
    discriminator_mapping: { "model-a": "openai", "model-b": "anthropic" },
  };

  it("quietly hides credentials before a provider choice is made", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    expect(getCredentialProviderFromSchema({}, multiProviderSchema)).toBeNull();
    expect(warn).not.toHaveBeenCalled();
    expect(
      getCredentialProviderFromSchema(
        { model: "model-a" },
        multiProviderSchema,
      ),
    ).toBe("openai");
  });

  it("still rejects a multi-provider schema with no discriminator", () => {
    expect(() =>
      getCredentialProviderFromSchema(
        {},
        { ...multiProviderSchema, discriminator: undefined },
      ),
    ).toThrow("Multi-provider credential input requires discriminator");
  });

  it("hides the input when a single-provider field's value is unmapped", () => {
    // Regression: this returned "codex" regardless of the transport, so
    // selecting `platform` still rendered — and auto-selected — a ChatGPT
    // connection that the platform transport never uses.
    expect(
      getCredentialProviderFromSchema(
        { transport: "platform" },
        autopilotSchema,
      ),
    ).toBeNull();
  });

  it("resolves the provider when the value is mapped", () => {
    expect(
      getCredentialProviderFromSchema(
        { transport: "codex_app_server" },
        autopilotSchema,
      ),
    ).toBe("codex");
  });

  it("resolves a saved legacy credential when the discriminator is unset", () => {
    expect(getCredentialProviderFromSchema({}, autopilotSchema, "codex")).toBe(
      "codex",
    );
  });

  it("still returns the lone provider when no discriminator is declared", () => {
    expect(getCredentialProviderFromSchema({}, githubSchema)).toBe("github");
  });
});

describe("credentialNotApplicable", () => {
  it("is true when the selection maps to no provider", () => {
    // Otto's `platform`: needs no credential, so the row should not
    // render at all — distinct from "unavailable" and from "still loading",
    // which a bare null could not express.
    expect(
      credentialNotApplicable({ transport: "platform" }, autopilotSchema),
    ).toBe(true);
  });

  it("is false when the selection maps to a provider", () => {
    expect(
      credentialNotApplicable(
        { transport: "codex_app_server" },
        autopilotSchema,
      ),
    ).toBe(false);
  });

  it("is true when neither a selection nor a legacy credential exists", () => {
    expect(credentialNotApplicable({}, autopilotSchema)).toBe(true);
  });

  it("is false when a legacy node has a saved credential", () => {
    expect(credentialNotApplicable({}, autopilotSchema, "codex")).toBe(false);
  });

  it("is false for a field with no discriminator at all", () => {
    expect(credentialNotApplicable({}, githubSchema)).toBe(false);
  });
});

describe("explicit credential-free selections", () => {
  it("keeps unknown routes visible instead of treating them as free", () => {
    expect(
      credentialNotApplicable(
        { transport: "retired-transport" },
        autopilotSchema,
      ),
    ).toBe(false);
  });

  it("does not silently exempt an unmapped model without an explicit free route", () => {
    expect(
      credentialNotApplicable(
        { transport: "typo" },
        {
          ...autopilotSchema,
          credential_free_discriminator_values: undefined,
        },
      ),
    ).toBe(false);
  });
});

describe("conditional credential requirements", () => {
  it.each([
    ["platform", false],
    ["codex_app_server", true],
    ["retired-transport", true],
    [undefined, false],
  ])(
    "marks %s required only when a credential is needed",
    (transport, expected) => {
      expect(
        credentialRequiredForSelection({ transport }, autopilotSchema),
      ).toBe(expected);
    },
  );
});

describe("toDisplayName", () => {
  it("keeps a brand's own spelling and title-cases the rest", () => {
    expect(toDisplayName("sam_gov")).toBe("SAM.gov");
    expect(toDisplayName("sandbox_co_in")).toBe("Sandbox.co.in");
    expect(toDisplayName("callrail")).toBe("CallRail");
    expect(toDisplayName("shipstation")).toBe("ShipStation");
    expect(toDisplayName("google_maps")).toBe("Google Maps");
  });
});

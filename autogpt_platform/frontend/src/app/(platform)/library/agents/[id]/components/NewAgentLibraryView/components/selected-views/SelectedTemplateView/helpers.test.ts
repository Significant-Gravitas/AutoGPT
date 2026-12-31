import { expect, test } from "vitest";
import {
  fallbackProviderFor,
  getTemplateCredentials,
  getTemplateFields,
  keepInputEdits,
} from "./helpers";
import { getStepCredentialChoice } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import type { CredentialsProvidersContextType } from "@/providers/agent-credentials/credentials-provider";

const key = { id: "saved", provider: "openai", type: "api_key" } as const;
const field = { credentials_provider: ["openai", "anthropic"] };
const platform = {
  ...key,
  provider: "anthropic",
  id: "system",
  is_system: true,
};
const providers = {
  openai: { savedCredentials: [key] },
  anthropic: { savedCredentials: [platform] },
} as unknown as CredentialsProvidersContextType;

test("a refused platform key cannot satisfy distinct step assignments", () => {
  const schema = { ...field, refuses_platform_credentials: true };
  expect(
    getStepCredentialChoice(schema, [key, platform], providers),
  ).toBeUndefined();
});

test("an explicit provider wins while automatic fallback waits for saved keys", () => {
  expect(
    fallbackProviderFor({ provider: "anthropic" }, field, providers, true),
  ).toBe("anthropic");
  expect(
    fallbackProviderFor(undefined, field, providers, true),
  ).toBeUndefined();
  expect(fallbackProviderFor(undefined, field, providers, false)).toBe(
    "openai",
  );
});

test("an unavailable step key or missing binding metadata requires an explicit choice", () => {
  const args = {
    draft: {},
    providers,
    nodeCredentials: [key],
    ...getTemplateFields(schema, {}),
  };
  const stepInputs = new Map([
    [
      "llm",
      [
        { required: true, credential: key },
        { required: true, credential: { ...key, id: "removed" } },
      ],
    ],
  ]);
  for (const inputs of [stepInputs, undefined]) {
    const result = getTemplateCredentials({ ...args, stepInputs: inputs });
    expect(result.canStart).toBe(false);
    expect(result.incompleteFields.has("llm")).toBe(true);
    expect(result.runCredentials).toEqual({});
  }
});
const schema = {
  required: ["llm"],
  properties: { llm: field },
};

test("only untouched required choices without defaults need step keys", () => {
  const fields = getTemplateFields(
    {
      required: ["llm", "single", "preset", "cleared", "switched"],
      properties: {
        llm: field,
        single: { credentials_provider: ["openai"] },
        preset: { ...field, default: key },
        cleared: field,
        switched: field,
        optional: field,
      },
    },
    { cleared: undefined, switched: { provider: "anthropic" } },
  );
  expect(fields.awaitingStepKeys).toEqual(["llm"]);
});

test("a provider choice shadows the default without sending a partial key", () => {
  const draft = { llm: { provider: "anthropic" } };
  const state = getTemplateCredentials({
    draft,
    stored: { llm: key },
    nodeCredentials: [key],
    providers: null,
    ...getTemplateFields(
      { ...schema, properties: { llm: { ...field, default: key } } },
      draft,
    ),
  });
  expect(state.credentials).toEqual({});
  expect(state.runCredentials).toEqual({});
  expect(state.displayedCredentials).toStrictEqual({ llm: undefined });
  expect(state.clearedFields.has("llm")).toBe(false);
  expect(state.canStart).toBe(false);
});

test("clearing a required single-provider key cannot reuse the preset key", () => {
  const draft = { llm: undefined };
  const state = getTemplateCredentials({
    draft,
    stored: { llm: key },
    providers,
    nodeCredentials: [],
    ...getTemplateFields(
      {
        required: ["llm"],
        properties: { llm: { credentials_provider: ["openai"] } },
      },
      draft,
    ),
  });
  expect(state.canStart).toBe(false);
});

test("an optional stored key must be saved as removed before starting without it", () => {
  const draft = { llm: undefined };
  const args = {
    draft,
    nodeCredentials: [],
    providers: null,
    ...getTemplateFields({ ...schema, required: [] }, draft),
  };
  const before = getTemplateCredentials({ ...args, stored: { llm: key } });
  expect(before.needsCredentialSave).toBe(true);
  expect(before.canStart).toBe(false);
  const after = getTemplateCredentials({ ...args, stored: {} });
  expect(after.needsCredentialSave).toBe(false);
  expect(after.clearedFields.has("llm")).toBe(true);
  expect(after.canStart).toBe(true);
});

test("an optional field's provider choice needs a key before starting", () => {
  const optional = { ...schema, required: [] };
  const start = (draft: Parameters<typeof getTemplateFields>[1]) =>
    getTemplateCredentials({
      draft,
      stored: {},
      nodeCredentials: [],
      providers,
      ...getTemplateFields(optional, draft),
    });
  // Untouched and deliberately emptied optional fields still start.
  expect(start({}).canStart).toBe(true);
  expect(start({ llm: undefined }).canStart).toBe(true);
  const pending = start({ llm: { provider: "anthropic" } });
  expect(pending.needsCredentialSave).toBe(false);
  expect(pending.canStart).toBe(false);
  expect(start({ llm: key }).canStart).toBe(true);
});

test("a retyped stored number is not an edit, so a reload keeps the refreshed value", () => {
  const schema = {
    properties: {
      count: { type: "number" },
      code: { type: "string" },
    },
  } as unknown as Parameters<typeof keepInputEdits>[3];
  expect(
    keepInputEdits(
      { count: 5, code: "05" },
      { count: "5", code: "05" },
      { count: 7, code: "06" },
      schema,
    ),
  ).toEqual({ count: 7, code: "06" });
});

test("a changed number and a reformatted text value both stay edits", () => {
  const schema = {
    properties: {
      count: { type: "number" },
      code: { type: "string" },
    },
  } as unknown as Parameters<typeof keepInputEdits>[3];
  expect(
    keepInputEdits(
      { count: 5, code: "05" },
      { count: "6", code: "5" },
      { count: 7, code: "06" },
      schema,
    ),
  ).toEqual({ count: "6", code: "5" });
});

test("an emptied stored number stays an edit", () => {
  const schema = {
    properties: { count: { type: "number" } },
  } as unknown as Parameters<typeof keepInputEdits>[3];
  expect(
    keepInputEdits({ count: 5 }, { count: "" }, { count: 7 }, schema),
  ).toEqual({ count: "" });
});

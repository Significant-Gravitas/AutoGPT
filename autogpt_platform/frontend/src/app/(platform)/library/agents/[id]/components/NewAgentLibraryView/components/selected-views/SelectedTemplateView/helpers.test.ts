import { expect, test } from "vitest";
import { getTemplateCredentials, getTemplateFields } from "./helpers";

const key = { id: "saved", provider: "openai", type: "api_key" } as const;
const field = { credentials_provider: ["openai", "anthropic"] };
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

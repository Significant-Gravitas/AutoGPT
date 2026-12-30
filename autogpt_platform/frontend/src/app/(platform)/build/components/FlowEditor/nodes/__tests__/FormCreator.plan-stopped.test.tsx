import { BlockUIType } from "@/app/(platform)/build/components/types";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { WorkOffReasonContext } from "@/app/(platform)/build/WorkOffReasonContext";
import {
  CredentialsProvidersContext,
  type CredentialsProvidersContextType,
} from "@/providers/agent-credentials/credentials-provider";
import { act, render, screen } from "@/tests/integrations/test-utils";
import type { RJSFSchema } from "@rjsf/utils";
import { beforeEach, expect, test } from "vitest";
import type { CustomNode } from "../CustomNode/CustomNode";
import { FormCreator } from "../FormCreator";

// Inside a block the server refuses a new file and a new account once the
// organization's plan has stopped. What is there stays to be used and removed.

const REASON = "Read-only until Acme's plan is renewed";
const NODE_ID = "report-node";
const SCHEMA = {
  type: "object",
  properties: {
    attachment: {
      advanced: false,
      title: "Attachment",
      type: "string",
      format: "file",
    },
    credentials: {
      advanced: false,
      credentials_provider: ["notion"],
      credentials_types: ["api_key"],
      properties: {
        id: { title: "Id", type: "string" },
        provider: { const: "notion", title: "Provider", type: "string" },
        type: { const: "api_key", title: "Type", type: "string" },
      },
      required: ["id", "provider", "type"],
      title: "Credentials",
      type: "object",
    },
  },
  required: ["credentials"],
} as unknown as RJSFSchema;

const SAVED = {
  id: "key-1",
  provider: "notion",
  type: "api_key",
  title: "Team notes",
};

function showBlock({
  offReason,
  saved = [],
  values = {},
}: {
  offReason: string | null;
  saved?: (typeof SAVED)[];
  values?: Record<string, unknown>;
}) {
  useNodeStore.setState({
    nodes: [
      {
        id: NODE_ID,
        type: "custom",
        position: { x: 0, y: 0 },
        data: {
          hardcodedValues: values,
          title: "Report",
          description: "",
          inputSchema: SCHEMA,
          outputSchema: {},
          uiType: BlockUIType.STANDARD,
          block_id: "block-1",
          costs: [],
          categories: [],
        },
      } as unknown as CustomNode,
    ],
  });
  const providers = {
    notion: {
      provider: "notion",
      providerName: "Notion",
      savedCredentials: saved,
      isSystemProvider: false,
    },
  } as unknown as CredentialsProvidersContextType;
  render(
    <CredentialsProvidersContext.Provider value={providers}>
      <WorkOffReasonContext value={offReason}>
        <FormCreator
          jsonSchema={SCHEMA}
          nodeId={NODE_ID}
          uiType={BlockUIType.STANDARD}
          showHandles={false}
        />
      </WorkOffReasonContext>
    </CredentialsProvidersContext.Provider>,
  );
}

function button(name: string | RegExp) {
  return screen.getByRole<HTMLButtonElement>("button", { name });
}

beforeEach(() => {
  useNodeStore.setState({ nodes: [], nodeAdvancedStates: {} });
});

test.each([
  ["while work can start", null, false],
  ["once the plan has stopped", REASON, true],
])(
  "a file and an account can be added %s: off is %s",
  (_when, offReason, isOff) => {
    showBlock({ offReason });

    expect(button("Upload Attachment").disabled).toBe(isOff);
    expect(button(/API key/i).disabled).toBe(isOff);
  },
);

test("says why, for a key as for a pointer", async () => {
  showBlock({ offReason: REASON });

  act(() => button("Upload Attachment").parentElement?.focus());
  expect((await screen.findByRole("tooltip")).textContent).toBe(REASON);
});

test("a file and a key that are there can still be removed", () => {
  showBlock({
    offReason: REASON,
    saved: [SAVED],
    values: {
      attachment: "workspace://file-1#application/pdf",
      credentials: SAVED,
    },
  });

  expect(button("Clear file").disabled).toBe(false);
  expect(screen.getAllByText(/Team notes/).length).toBeGreaterThan(0);
  expect(button(/API key/i).disabled).toBe(true);
});

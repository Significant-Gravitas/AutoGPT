import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import {
  getBoundStepChoice,
  getBoundStepInputs,
  getNodeCredentialsKey,
  getSavedNodeCredentials,
  getStepInputs,
  toCredentialsInput,
} from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/node-credentials";
import type { CredentialsMetaInput } from "@/lib/autogpt-server-api/types";
import { CredentialsProvidersContext } from "@/providers/agent-credentials/credentials-provider";
import { useCallback, useContext, useState } from "react";

type CredentialValues = Record<string, CredentialsMetaInput>;

const NO_NODE_CREDENTIALS: CredentialsMetaInput[] = [];

interface Args {
  /** Whether fields start on the keys picked on the steps. */
  startsOnStepKeys: boolean;
}

/**
 * The run dialog's credentials, which outlive the dialog. A key it picked
 * itself follows the steps' keys: when those change, it is picked again. A key
 * the user picked stays, and so does a field they set to none.
 */
export function useRunCredentials({ startsOnStepKeys }: Args) {
  const subGraphs = useGraphStore((state) =>
    startsOnStepKeys ? state.loadedGraph?.sub_graphs : undefined,
  );
  const schema = useGraphStore((state) => state.credentialsInputSchema);
  const providers = useContext(CredentialsProvidersContext);
  // Run and Schedule stay mounted during canvas edits. Only the open Run
  // dialog needs to follow the steps.
  const nodes = useNodeStore((state) =>
    startsOnStepKeys ? state.nodes : undefined,
  );
  const graphs = [
    {
      nodes: nodes?.map(({ id, data }) => ({
        id:
          typeof data.metadata?.backend_id === "string"
            ? data.metadata.backend_id
            : id,
        input_default: data.hardcodedValues,
      })),
    },
    ...(subGraphs ?? []),
  ];
  const nodeCredentials = startsOnStepKeys
    ? getSavedNodeCredentials(getStepInputs(graphs))
    : NO_NODE_CREDENTIALS;
  const [credentialValues, setCredentialValues] = useState<CredentialValues>(
    {},
  );
  const [automaticFields, setAutomaticFields] = useState<string[]>([]);
  const [clearedFields, setClearedFields] = useState<string[]>([]);
  const nodeCredentialsKey = getNodeCredentialsKey(nodeCredentials);
  const [pickedFor, setPickedFor] = useState(nodeCredentialsKey);

  // Dropped while rendering, so the dialog picks them again in the same pass
  if (pickedFor !== nodeCredentialsKey) {
    setPickedFor(nodeCredentialsKey);
    setAutomaticFields([]);
    setCredentialValues((values) => withoutFields(values, automaticFields));
  }

  const handleCredentialFieldChange = useCallback(
    (key: string, value?: CredentialsMetaInput) => {
      setAutomaticFields((fields) => fields.filter((field) => field !== key));
      setClearedFields((fields) => {
        const others = fields.filter((field) => field !== key);
        return value ? others : [...others, key];
      });
      setCredentialValues((values) =>
        value ? { ...values, [key]: value } : withoutFields(values, [key]),
      );
    },
    [],
  );

  const handleAutoSelectCredential = useCallback(
    (key: string, value: CredentialsMetaInput) => {
      setAutomaticFields((fields) =>
        fields.includes(key) ? fields : [...fields, key],
      );
      setCredentialValues((values) => ({ ...values, [key]: value }));
    },
    [],
  );

  function replaceCredentialValues(values: CredentialValues) {
    setAutomaticFields([]);
    setClearedFields([]);
    setCredentialValues(values);
  }

  // A manual choice or clear wins over saved keys, even after reopening.
  // Automatic defaults must never overwrite a step's own assignment.
  const stepKeyStates = new Map<string, "per-step" | "incomplete">();
  const restoreStepKeys = new Map<string, () => void>();
  const runValues = { ...credentialValues };
  if (startsOnStepKeys && schema) {
    for (const [key, inputs] of getBoundStepInputs(graphs, schema)) {
      const choice = getBoundStepChoice(
        schema.properties[key],
        inputs,
        providers,
      );
      if (
        clearedFields.includes(key) ||
        (credentialValues[key] && !automaticFields.includes(key))
      ) {
        if (choice === "per-step") {
          restoreStepKeys.set(key, () => {
            setClearedFields((fields) =>
              fields.filter((field) => field !== key),
            );
            setCredentialValues((values) => withoutFields(values, [key]));
          });
        }
        continue;
      }
      if (choice === "per-step" || choice === "incomplete") {
        stepKeyStates.set(key, choice);
        delete runValues[key];
      } else if (choice) {
        runValues[key] = toCredentialsInput(choice);
      }
    }
  }

  return {
    nodeCredentials,
    credentialValues: runValues,
    stepKeyStates,
    restoreStepKeys,
    clearedFields,
    handleCredentialFieldChange,
    handleAutoSelectCredential,
    replaceCredentialValues,
  };
}

function withoutFields(values: CredentialValues, fields: string[]) {
  return Object.fromEntries(
    Object.entries(values).filter(([key]) => !fields.includes(key)),
  );
}

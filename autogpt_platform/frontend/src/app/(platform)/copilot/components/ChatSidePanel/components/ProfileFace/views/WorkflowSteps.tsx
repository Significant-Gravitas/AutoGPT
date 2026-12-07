"use client";

import { ChainTile } from "@/app/(platform)/team/[expertId]/components/ChainTile";
import type { ExpertWorkflowChainItem } from "@/app/api/__generated__/models/expertWorkflowChainItem";
import type { ExpertWorkflowChainItemKind } from "@/app/api/__generated__/models/expertWorkflowChainItemKind";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { Text } from "@/components/atoms/Text/Text";
import { toDisplayName } from "@/components/renderers/InputRenderer/custom/CredentialField/helpers";

const KIND_LABELS: Record<ExpertWorkflowChainItemKind, string> = {
  integration: "Integration",
  input: "Input",
  output: "Output",
  trigger: "Trigger",
  agent: "Workflow",
  ai: "AI model",
  mcp: "MCP tool",
  human: "Human review",
};

interface Props {
  chain: ExpertWorkflowChainItem[];
}

/** The workflow's steps top to bottom, with the same tiles as its card on
 *  the expert's page; a row of them would not fit the panel. */
export function WorkflowSteps({ chain }: Props) {
  return (
    <ol className="flex flex-col rounded-2xl border border-border-base bg-surface p-1.5">
      {chain.map((item, index) => (
        <li
          key={`${item.kind}-${item.provider ?? ""}-${index}`}
          className="flex min-w-0 items-center gap-3 rounded-lg px-2.5 py-1.5"
        >
          <ChainTile item={item} size="sm" />
          <span className="flex min-w-0 flex-1 flex-col">
            <OverflowText
              value={
                item.provider
                  ? toDisplayName(item.provider)
                  : KIND_LABELS[item.kind]
              }
              variant="body"
              tone="primary"
              overflow="fade"
            />
            {item.provider && (
              <Text as="span" variant="body" tone="muted">
                {KIND_LABELS[item.kind]}
              </Text>
            )}
          </span>
          <Text as="span" variant="body" tone="subtle" tabular>
            {index + 1}
          </Text>
        </li>
      ))}
    </ol>
  );
}

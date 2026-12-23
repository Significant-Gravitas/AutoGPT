import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { NodeExecutionResult } from "@/app/api/__generated__/models/nodeExecutionResult";
import type { OutputMetadata } from "@/components/contextual/OutputRenderers";
import { globalRegistry } from "@/components/contextual/OutputRenderers";
import React from "react";

export type NodeDataType = "input" | "output";

export function getExecutionSummary(results: NodeExecutionResult[]) {
  let running = 0;
  let completed = 0;
  let failed = 0;
  for (const { status } of results) {
    if (status === AgentExecutionStatus.RUNNING) running++;
    if (status === AgentExecutionStatus.COMPLETED) completed++;
    if (status === AgentExecutionStatus.FAILED) failed++;
  }
  const total = results.length;
  const other = total - running - completed - failed;
  const parts = [
    `${total} ${total === 1 ? "execution" : "executions"}`,
    `${running} running`,
    `${completed} completed`,
  ];
  if (failed) parts.push(`${failed} failed`);
  if (other) parts.push(`${other} other`);
  return parts.join(" · ");
}

export type OutputItem = {
  key: string;
  value: unknown;
  metadata?: OutputMetadata;
  renderer: any;
};

export const normalizeToArray = (value: unknown) => {
  if (value === undefined) return [];
  return Array.isArray(value) ? value : [value];
};

export const getExecutionData = (
  result: NodeExecutionResult,
  dataType: NodeDataType,
  pinName: string,
) => {
  if (dataType === "input") {
    return result.input_data;
  }

  return result.output_data?.[pinName];
};

export const createOutputItems = (
  dataArray: unknown[],
  scope?: { organizationId: string | null; teamId: string | null },
): Array<OutputItem> => {
  const items: Array<OutputItem> = [];

  dataArray.forEach((value, index) => {
    const metadata: OutputMetadata = {};
    if (scope) {
      metadata.organizationId = scope.organizationId;
      metadata.teamId = scope.teamId;
    }

    if (
      typeof value === "object" &&
      value !== null &&
      !React.isValidElement(value)
    ) {
      const objValue = value as any;
      if (objValue.type) metadata.type = objValue.type;
      if (objValue.mimeType) metadata.mimeType = objValue.mimeType;
      if (objValue.filename) metadata.filename = objValue.filename;
      if (objValue.language) metadata.language = objValue.language;
    }

    const renderer = globalRegistry.getRenderer(value, metadata);
    if (renderer) {
      items.push({
        key: `item-${index}`,
        value,
        metadata,
        renderer,
      });
    } else {
      const textRenderer = globalRegistry
        .getAllRenderers()
        .find((r) => r.name === "TextRenderer");
      if (textRenderer) {
        items.push({
          key: `item-${index}`,
          value:
            typeof value === "string" ? value : JSON.stringify(value, null, 2),
          metadata,
          renderer: textRenderer,
        });
      }
    }
  });

  return items;
};

export const getExecutionEntries = (
  result: NodeExecutionResult,
  dataType: NodeDataType,
) => {
  const data = dataType === "input" ? result.input_data : result.output_data;
  return Object.entries(data || {});
};

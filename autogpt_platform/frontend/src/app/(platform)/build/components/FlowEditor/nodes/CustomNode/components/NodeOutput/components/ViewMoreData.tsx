import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RunStatusBadge } from "@/components/molecules/RunStatusBadge/RunStatusBadge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { beautifyString, cn } from "@/lib/utils";
import { ContentRenderer } from "./ContentRenderer";
import { ScrollArea } from "@/components/molecules/ScrollArea/ScrollArea";
import { useState } from "react";
import { NodeDataViewer } from "./NodeDataViewer/NodeDataViewer";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { useShallow } from "zustand/react/shallow";
import {
  NodeDataType,
  getExecutionEntries,
  getExecutionSummary,
  normalizeToArray,
} from "../helpers";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

export const ViewMoreData = ({
  nodeId,
  dataType = "output",
}: {
  nodeId: string;
  dataType?: NodeDataType;
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const { toast } = useToast();
  const executionResults = useNodeStore(
    useShallow((state) => state.getNodeExecutionResults(nodeId)),
  );

  const reversedExecutionResults = [...executionResults].reverse();
  const summary = getExecutionSummary(executionResults);

  const handleCopy = (key: string, value: any) => {
    const textToCopy =
      typeof value === "object"
        ? JSON.stringify(value, null, 2)
        : String(value);
    navigator.clipboard.writeText(textToCopy);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 2000);
  };

  const copyExecutionId = (executionId: string) => {
    navigator.clipboard.writeText(executionId || "N/A").then(() => {
      toast({
        title: "Execution ID copied to clipboard!",
        duration: 2000,
      });
    });
  };

  return (
    <Dialog
      title="View Data"
      styling={{ width: "600px", paddingRight: "16px" }}
    >
      <Text variant="small" tone="secondary" className="my-2">
        {summary}
      </Text>
      <Dialog.Trigger>
        <Button
          variant="secondary"
          size="small"
          className="h-fit w-fit min-w-0"
        >
          <Text
            variant="small"
            weight="medium"
            leading="4"
            as="span"
            tone="inherit"
          >
            View More
          </Text>
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <div className={cn("flex flex-col gap-4", HIDDEN_FROM_REPLAY)}>
          <Text variant="h4" tone="primary">
            Complete {dataType === "input" ? "Input" : "Output"} Data
          </Text>
          <Text variant="small" tone="secondary">
            {summary}
          </Text>

          <ScrollArea className="h-full">
            <div className="flex flex-col gap-4">
              {reversedExecutionResults.map((result) => (
                <div
                  key={result.node_exec_id}
                  role="group"
                  aria-label={`Execution ${result.node_exec_id}`}
                  className="rounded-3xl border border-node-border bg-surface p-4 shadow-sm"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <RunStatusBadge status={result.status} />
                    <Text variant="body" tone="secondary">
                      Execution ID:
                    </Text>
                    <div className="min-w-0 rounded-pill border border-border-strong bg-surface-muted px-2 py-1">
                      <Text
                        variant="small"
                        weight="medium"
                        mono
                        className="break-all"
                        leading="4"
                        as="p"
                      >
                        {result.node_exec_id}
                      </Text>
                    </div>
                    <Button
                      variant="ghost"
                      size="icon-2xs"
                      shape="pill"
                      onClick={() => copyExecutionId(result.node_exec_id)}
                      aria-label="Copy execution ID"
                      withTooltip={false}
                    >
                      <Icon icon={Copy01Icon} size={14} />
                    </Button>
                  </div>

                  <div className="mt-4 flex flex-col gap-4">
                    {getExecutionEntries(result, dataType).map(
                      ([key, value]) => {
                        const normalizedValue = normalizeToArray(value);
                        return (
                          <div key={key} className="flex flex-col gap-2">
                            <div className="flex items-center gap-2">
                              <Text
                                variant="body"
                                weight="semibold"
                                tone="secondary"
                              >
                                Pin:
                              </Text>
                              <Text variant="body" weight="medium" tone="body">
                                {beautifyString(key)}
                              </Text>
                            </div>
                            <div className="w-full space-y-2">
                              <Text
                                variant="body"
                                weight="semibold"
                                tone="secondary"
                              >
                                Data:
                              </Text>
                              <div className="relative space-y-2">
                                {normalizedValue.map((item, index) => (
                                  <div key={index}>
                                    <ContentRenderer
                                      value={item}
                                      shortContent={false}
                                    />
                                  </div>
                                ))}

                                <div className="mt-1 flex justify-end gap-1">
                                  <NodeDataViewer
                                    data={normalizedValue}
                                    pinName={key}
                                    execId={result.node_exec_id}
                                    isViewMoreData={true}
                                    dataType={dataType}
                                  />
                                  <Button
                                    variant={
                                      copiedKey ===
                                      `${result.node_exec_id}-${key}`
                                        ? "success"
                                        : "secondary"
                                    }
                                    size="icon-sm"
                                    shape="pill"
                                    tone="base"
                                    aria-label={
                                      dataType === "input"
                                        ? "Copy input"
                                        : "Copy output"
                                    }
                                    withTooltip={false}
                                    onClick={() =>
                                      handleCopy(
                                        `${result.node_exec_id}-${key}`,
                                        normalizedValue,
                                      )
                                    }
                                  >
                                    {copiedKey ===
                                    `${result.node_exec_id}-${key}` ? (
                                      <Icon
                                        icon={Tick02Icon}
                                        size={16}
                                        tone="success"
                                      />
                                    ) : (
                                      <Icon icon={Copy01Icon} size={16} />
                                    )}
                                  </Button>
                                </div>
                              </div>
                            </div>
                          </div>
                        );
                      },
                    )}
                  </div>
                </div>
              ))}
            </div>
          </ScrollArea>
        </div>
      </Dialog.Content>
    </Dialog>
  );
};

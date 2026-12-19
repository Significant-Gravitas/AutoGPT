import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import {
  OutputActions,
  OutputItem,
} from "@/components/contextual/OutputRenderers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { beautifyString, cn } from "@/lib/utils";
import React, { FC } from "react";
import { useNodeDataViewer } from "./useNodeDataViewer";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { useShallow } from "zustand/react/shallow";
import { NodeDataType } from "../../helpers";
import {
  ArrowExpand01Icon,
  Copy01Icon,
  Download04Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

export interface NodeDataViewerProps {
  data?: any;
  pinName: string;
  nodeId?: string;
  execId?: string;
  isViewMoreData?: boolean;
  dataType?: NodeDataType;
}

export const NodeDataViewer: FC<NodeDataViewerProps> = ({
  data,
  pinName,
  nodeId,
  execId = "N/A",
  isViewMoreData = false,
  dataType = "output",
}) => {
  const executionResults = useNodeStore(
    useShallow((state) =>
      nodeId ? state.getNodeExecutionResults(nodeId) : [],
    ),
  );
  const latestInputData = useNodeStore(
    useShallow((state) =>
      nodeId ? state.getLatestNodeInputData(nodeId) : undefined,
    ),
  );
  const accumulatedOutputData = useNodeStore(
    useShallow((state) =>
      nodeId ? state.getAccumulatedNodeOutputData(nodeId) : {},
    ),
  );

  const resolvedData =
    data ??
    (dataType === "input"
      ? (latestInputData ?? {})
      : (accumulatedOutputData[pinName] ?? []));

  const {
    outputItems,
    copyExecutionId,
    handleCopyItem,
    handleDownloadItem,
    dataArray,
    copiedIndex,
    groupedExecutions,
    totalGroupedItems,
    handleCopyGroupedItem,
    handleDownloadGroupedItem,
    copiedKey,
  } = useNodeDataViewer(
    resolvedData,
    pinName,
    execId,
    executionResults,
    dataType,
  );

  const shouldGroupExecutions = groupedExecutions.length > 0;
  return (
    <Dialog title="Data Preview" styling={{ width: "600px" }}>
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>
            <Dialog.Trigger>
              <Button
                variant="secondary"
                size="icon-sm"
                shape="pill"
                tone="base"
                aria-label={
                  dataType === "input" ? "View input data" : "View output data"
                }
                withTooltip={false}
              >
                <Icon
                  icon={ArrowExpand01Icon}
                  size={isViewMoreData ? 16 : 12}
                />
              </Button>
            </Dialog.Trigger>
          </TooltipTrigger>
          <TooltipContent>
            <p>View Data</p>
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <Text variant="large" weight="medium" tone="primary">
                Full {dataType === "input" ? "Input" : "Output"} Preview
              </Text>
            </div>
            <div className="rounded-pill border border-border-strong bg-surface-hover px-3 py-1.5">
              <Text variant="small" weight="medium" leading="4" as="div">
                {shouldGroupExecutions ? totalGroupedItems : dataArray.length}{" "}
                item
                {shouldGroupExecutions
                  ? totalGroupedItems !== 1
                    ? "s"
                    : ""
                  : dataArray.length !== 1
                    ? "s"
                    : ""}{" "}
                total
              </Text>
            </div>
          </div>
          <Text variant="body" leading="5" tone="secondary" as="div">
            {shouldGroupExecutions ? (
              <div>
                Pin:{" "}
                <Text
                  variant="body"
                  weight="semibold"
                  leading="5"
                  as="span"
                  tone="inherit"
                >
                  {beautifyString(pinName)}
                </Text>
              </div>
            ) : (
              <>
                <div className="flex items-center gap-2">
                  <Text variant="body" tone="secondary">
                    Execution ID:
                  </Text>
                  <div className="rounded-pill border border-border-strong bg-surface-muted px-2 py-1">
                    <Text
                      variant="small"
                      weight="medium"
                      mono
                      leading="4"
                      as="p"
                    >
                      {execId}
                    </Text>
                  </div>
                  <Button
                    variant="ghost"
                    size="icon-2xs"
                    shape="pill"
                    onClick={copyExecutionId}
                    aria-label="Copy execution ID"
                    withTooltip={false}
                  >
                    <Icon icon={Copy01Icon} size={14} />
                  </Button>
                </div>
                <div className="mt-2">
                  Pin:{" "}
                  <Text
                    variant="body"
                    weight="semibold"
                    leading="5"
                    as="span"
                    tone="inherit"
                  >
                    {beautifyString(pinName)}
                  </Text>
                </div>
              </>
            )}
          </Text>
        </div>

        <div className={cn("flex-1", HIDDEN_FROM_REPLAY)}>
          <div className="my-4">
            {shouldGroupExecutions ? (
              <div className="space-y-4">
                {groupedExecutions.map((execution) => (
                  <div
                    key={execution.execId}
                    className="rounded-3xl border border-node-border bg-surface p-4 shadow-sm"
                  >
                    <div className="flex items-center gap-2">
                      <Text variant="body" tone="secondary">
                        Execution ID:
                      </Text>
                      <div className="rounded-pill border border-border-strong bg-surface-muted px-2 py-1">
                        <Text
                          variant="small"
                          weight="medium"
                          mono
                          leading="4"
                          as="p"
                        >
                          {execution.execId}
                        </Text>
                      </div>
                    </div>
                    <div className="mt-2 space-y-4">
                      {execution.outputItems.length > 0 ? (
                        execution.outputItems.map((item, index) => (
                          <div key={item.key} className="group">
                            <OutputItem
                              value={item.value}
                              metadata={item.metadata}
                              renderer={item.renderer}
                            />
                            <div className="mt-2 flex gap-3">
                              <Button
                                variant="secondary"
                                size="icon-xs"
                                shape="pill"
                                withTooltip={false}
                                onClick={() =>
                                  handleCopyGroupedItem(
                                    execution.execId,
                                    index,
                                    item,
                                  )
                                }
                                aria-label="Copy item"
                              >
                                {copiedKey ===
                                `${execution.execId}-${index}` ? (
                                  <Icon
                                    icon={Tick02Icon}
                                    tone="success"
                                    className="size-4"
                                  />
                                ) : (
                                  <Icon
                                    icon={Copy01Icon}
                                    tone="base"
                                    className="size-4"
                                  />
                                )}
                              </Button>
                              <Button
                                variant="secondary"
                                size="icon-xs"
                                shape="pill"
                                withTooltip={false}
                                onClick={() => handleDownloadGroupedItem(item)}
                                aria-label="Download item"
                              >
                                <Icon
                                  icon={Download04Icon}
                                  tone="base"
                                  className="size-4"
                                />
                              </Button>
                            </div>
                          </div>
                        ))
                      ) : (
                        <div className="py-4 text-center text-foreground-tertiary">
                          No data available
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            ) : dataArray.length > 0 ? (
              <div className="space-y-4">
                {outputItems.map((item, index) => (
                  <div key={item.key} className="group">
                    <OutputItem
                      value={item.value}
                      metadata={item.metadata}
                      renderer={item.renderer}
                    />
                    <div className="mt-2 flex gap-3">
                      <Button
                        variant="secondary"
                        size="icon-xs"
                        shape="pill"
                        withTooltip={false}
                        onClick={() => handleCopyItem(index)}
                        aria-label="Copy item"
                      >
                        {copiedIndex === index ? (
                          <Icon
                            icon={Tick02Icon}
                            tone="success"
                            className="size-4"
                          />
                        ) : (
                          <Icon
                            icon={Copy01Icon}
                            tone="base"
                            className="size-4"
                          />
                        )}
                      </Button>
                      <Button
                        variant="secondary"
                        size="icon-xs"
                        shape="pill"
                        withTooltip={false}
                        onClick={() => handleDownloadItem(index)}
                        aria-label="Download item"
                      >
                        <Icon
                          icon={Download04Icon}
                          tone="base"
                          className="size-4"
                        />
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="py-8 text-center text-foreground-tertiary">
                No data available
              </div>
            )}
          </div>
        </div>

        <div className="flex justify-end pt-4">
          {outputItems.length > 1 && (
            <OutputActions
              items={outputItems.map((item) => ({
                value: item.value,
                metadata: item.metadata,
                renderer: item.renderer,
              }))}
              isPrimary
            />
          )}
        </div>
      </Dialog.Content>
    </Dialog>
  );
};

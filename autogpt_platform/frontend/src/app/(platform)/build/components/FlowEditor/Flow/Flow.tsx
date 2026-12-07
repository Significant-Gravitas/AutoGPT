import { useGetV1GetSpecificGraph } from "@/app/api/__generated__/endpoints/graphs/graphs";
import { okData } from "@/app/api/helpers";
import { ErrorBoundary } from "@/components/molecules/ErrorBoundary/ErrorBoundary";
import { FloatingReviewsPanel } from "@/components/organisms/FloatingReviewsPanel/FloatingReviewsPanel";
import { BuilderChatPanel } from "../../BuilderChatPanel/BuilderChatPanel";
import { Background, ReactFlow } from "@xyflow/react";
import { parseAsString, useQueryStates } from "nuqs";
import { MouseEvent, ReactNode, useCallback, useMemo } from "react";
import { useShallow } from "zustand/react/shallow";
import { useGraphStore } from "../../../stores/graphStore";
import { useNodeStore } from "../../../stores/nodeStore";
import { BuilderActions } from "../../BuilderActions/BuilderActions";
import { useBuilderDockRow } from "../../BuilderDock/useBuilderDockRow";
import { DraftRecoveryPopup } from "../../DraftRecoveryDialog/DraftRecoveryPopup";
import { FloatingSafeModeToggle } from "../../FloatingSafeModeToogle";
import NewControlPanel from "../../NewControlPanel/NewControlPanel";
import { BlockMenuDock } from "../../NewControlPanel/NewBlockMenu/BlockMenuDock/BlockMenuDock";
import { ReadOnlyBanner } from "../../ReadOnlyBanner/ReadOnlyBanner";
import CustomEdge from "../edges/CustomEdge";
import { useCustomEdge } from "../edges/useCustomEdge";
import { CustomNode } from "../nodes/CustomNode/CustomNode";
import { CustomControls } from "./components/CustomControl";
import { GraphLoadingBox } from "./components/GraphLoadingBox";
import { RunningBackground } from "./components/RunningBackground";
import { TriggerAgentBanner } from "./components/TriggerAgentBanner";
import { retryUnlessClientError } from "../../../helpers/graphLoadError";
import { resolveCollisions } from "./helpers/resolve-collision";
import { useCopyPaste } from "./useCopyPaste";
import { useFlow } from "./useFlow";
import { useFlowRealtime } from "./useFlowRealtime";

import "@xyflow/react/dist/style.css";
import "./flow.css";

const DELETE_KEY_CODES = ["Backspace", "Delete"];

export const Flow = () => {
  const [{ flowID, flowExecutionID }] = useQueryStates({
    flowID: parseAsString,
    flowExecutionID: parseAsString,
  });

  const { data: graph } = useGetV1GetSpecificGraph(
    flowID ?? "",
    {},
    {
      query: {
        select: okData,
        enabled: !!flowID,
        retry: retryUnlessClientError,
      },
    },
  );

  // for loading purpose
  const {
    onDragOver,
    onDrop,
    isFlowContentLoading,
    isInitialLoadComplete,
    isLocked,
    setIsLocked,
    isReadOnly,
  } = useFlow();

  // This hook is used for websocket realtime updates.
  useFlowRealtime();

  // Copy/paste functionality
  useCopyPaste(isReadOnly);

  const dockRowRef = useBuilderDockRow();

  const isGraphRunning = useGraphStore(
    useShallow((state) => state.isGraphRunning),
  );

  return (
    // contain-size: the docked panels' content (a long block list or chat)
    // must not stretch the page; the row takes the page's height, not theirs.
    <div
      ref={dockRowRef}
      className="relative flex h-full w-full overflow-hidden contain-size"
    >
      {!isReadOnly && <BlockMenuDock />}
      <div className="relative min-w-0 flex-1">
        <FlowCanvas
          onDragOver={onDragOver}
          onDrop={onDrop}
          isFlowContentLoading={isFlowContentLoading}
          isLocked={isLocked}
          setIsLocked={setIsLocked}
          isReadOnly={isReadOnly}
          isGraphRunning={isGraphRunning}
        >
          {/* Created here, not in FlowCanvas, so a node or edge change re-renders
              the canvas but hands these panels the same elements and skips them. */}
          {graph && !isReadOnly && (
            <FloatingSafeModeToggle
              graph={graph}
              className="top-32 right-2 p-2"
            />
          )}
          <DraftRecoveryPopup isInitialLoadComplete={isInitialLoadComplete} />
        </FlowCanvas>
        {/* In the canvas column, so it stays in the canvas's corner beside
            the docked chat rather than over it. */}
        {/* TODO: Need to update it in future - also do not send executionId as prop - rather use useQueryState inside the component */}
        <FloatingReviewsPanel
          executionId={flowExecutionID || undefined}
          graphId={flowID || undefined}
          className="absolute"
        />
      </div>
      <ErrorBoundary context="BuilderChatPanel" fallback={null}>
        <BuilderChatPanel />
      </ErrorBoundary>
    </div>
  );
};

interface FlowCanvasProps
  extends Pick<
    ReturnType<typeof useFlow>,
    | "onDragOver"
    | "onDrop"
    | "isFlowContentLoading"
    | "isLocked"
    | "setIsLocked"
    | "isReadOnly"
  > {
  isGraphRunning: boolean;
  children: ReactNode;
}

/**
 * The only part of the builder that subscribes to `nodes` and `edges`, which
 * change on every drag frame and every field edit.
 */
function FlowCanvas({
  onDragOver,
  onDrop,
  isFlowContentLoading,
  isLocked,
  setIsLocked,
  isReadOnly,
  isGraphRunning,
  children,
}: FlowCanvasProps) {
  const nodes = useNodeStore((state) => state.nodes);
  const setNodes = useNodeStore((state) => state.setNodes);
  const onNodesChange = useNodeStore((state) => state.onNodesChange);
  const hasWebhookNodes = useNodeStore((state) => state.hasWebhookNodes());

  const nodeTypes = useMemo(() => ({ custom: CustomNode }), []);
  const edgeTypes = useMemo(() => ({ custom: CustomEdge }), []);

  const onNodeContextMenu = useCallback((event: MouseEvent) => {
    event.preventDefault();
  }, []);

  const onNodeDragStop = useCallback(() => {
    const currentNodes = useNodeStore.getState().nodes;
    setNodes(
      resolveCollisions(currentNodes, {
        maxIterations: Infinity,
        overlapThreshold: 0.5,
        margin: 15,
      }),
    );
  }, [setNodes]);

  const { edges, onConnect, onEdgesChange } = useCustomEdge();

  return (
    <ReactFlow
      nodes={nodes}
      onNodesChange={onNodesChange}
      nodeTypes={nodeTypes}
      edgeTypes={edgeTypes}
      edges={edges}
      onConnect={onConnect}
      onEdgesChange={onEdgesChange}
      onNodeDragStop={onNodeDragStop}
      onNodeContextMenu={onNodeContextMenu}
      maxZoom={2}
      minZoom={0.05}
      onDragOver={onDragOver}
      onDrop={onDrop}
      nodesDraggable={!isLocked}
      nodesConnectable={!isLocked}
      elementsSelectable={!isLocked}
      deleteKeyCode={DELETE_KEY_CODES}
    >
      <Background />
      <CustomControls
        setIsLocked={setIsLocked}
        isLocked={isLocked}
        isReadOnly={isReadOnly}
      />
      <NewControlPanel isReadOnly={isReadOnly} />
      {isReadOnly && <ReadOnlyBanner />}
      {!isReadOnly &&
        (hasWebhookNodes ? <TriggerAgentBanner /> : <BuilderActions />)}
      <GraphLoadingBox flowContentLoading={isFlowContentLoading} />
      {isGraphRunning && <RunningBackground />}
      {children}
    </ReactFlow>
  );
}

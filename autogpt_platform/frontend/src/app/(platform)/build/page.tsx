"use client";
import { ReactFlowProvider } from "@xyflow/react";
import { BuildTabIntro } from "./components/BuildTabIntro/BuildTabIntro";
import { Flow } from "./components/FlowEditor/Flow/Flow";
import { MobileWarning } from "./components/MobileWarning/MobileWarning";
import { useBuilderPage } from "./useBuilderPage";

export default function BuilderPage() {
  const { canvasKey } = useBuilderPage();
  return (
    <div className="relative h-full w-full">
      <ReactFlowProvider key={canvasKey}>
        <Flow />
      </ReactFlowProvider>
      <MobileWarning />
      <BuildTabIntro />
    </div>
  );
}

"use client";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ReactFlowProvider } from "@xyflow/react";
import { BuildTabIntro } from "./components/BuildTabIntro/BuildTabIntro";
import { Flow } from "./components/FlowEditor/Flow/Flow";
import { MobileWarning } from "./components/MobileWarning/MobileWarning";

export default function BuilderPage() {
  const { user } = useAuth();
  return (
    <div className="relative h-full w-full">
      <ReactFlowProvider key={user?.id ?? "signed-out"}>
        <Flow />
      </ReactFlowProvider>
      <MobileWarning />
      <BuildTabIntro />
    </div>
  );
}

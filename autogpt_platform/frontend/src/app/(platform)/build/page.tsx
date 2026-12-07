"use client";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ReactFlowProvider } from "@xyflow/react";
import { useState } from "react";
import { BuildTabIntro } from "./components/BuildTabIntro/BuildTabIntro";
import { Flow } from "./components/FlowEditor/Flow/Flow";
import { MobileWarning } from "./components/MobileWarning/MobileWarning";

export default function BuilderPage() {
  const userID = useAuth().user?.id ?? null;
  const [canvas, setCanvas] = useState({ userID, generation: 0 });

  if (canvas.userID !== userID) {
    // The first account to arrive is the one the page loaded for. Remounting the
    // canvas then would drop a click made while the page hydrates.
    const isFirstAccount = canvas.userID === null && canvas.generation === 0;
    setCanvas({
      userID,
      generation: isFirstAccount ? 0 : canvas.generation + 1,
    });
  }

  return (
    <div className="relative h-full w-full">
      <ReactFlowProvider key={canvas.generation}>
        <Flow />
      </ReactFlowProvider>
      <MobileWarning />
      <BuildTabIntro />
    </div>
  );
}

import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useState } from "react";

export function useBuilderPage() {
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

  return { canvasKey: canvas.generation };
}

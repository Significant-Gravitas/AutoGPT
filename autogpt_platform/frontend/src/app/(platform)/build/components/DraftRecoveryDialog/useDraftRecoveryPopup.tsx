import { useEffect, useRef } from "react";
import { useDraftManager } from "../FlowEditor/Flow/useDraftManager";
import { isKey } from "@/lib/keyboard";

export const useDraftRecoveryPopup = (isInitialLoadComplete: boolean) => {
  const popupRef = useRef<HTMLDivElement>(null);

  const {
    isRecoveryOpen: isOpen,
    savedAt,
    nodeCount,
    edgeCount,
    diff,
    isFromEarlierVersion,
    loadDraft: onLoad,
    discardDraft: onDiscard,
    closeRecovery,
  } = useDraftManager(isInitialLoadComplete);

  useEffect(() => {
    if (!isOpen) return;

    const handleClickOutside = (event: MouseEvent) => {
      if (
        popupRef.current &&
        !popupRef.current.contains(event.target as Node)
      ) {
        closeRecovery();
      }
    };

    // Captured, because the canvas stops its own mouse presses on the way up.
    const timeoutId = setTimeout(() => {
      document.addEventListener("mousedown", handleClickOutside, true);
    }, 100);

    return () => {
      clearTimeout(timeoutId);
      document.removeEventListener("mousedown", handleClickOutside, true);
    };
  }, [isOpen, closeRecovery]);

  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (event: KeyboardEvent) => {
      if (isKey(event, "Escape")) {
        closeRecovery();
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen, closeRecovery]);
  return {
    popupRef,
    isOpen,
    nodeCount,
    edgeCount,
    diff,
    isFromEarlierVersion,
    savedAt,
    onLoad,
    onDiscard,
  };
};

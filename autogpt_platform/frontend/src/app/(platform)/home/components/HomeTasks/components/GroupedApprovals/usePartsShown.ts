import { useEffect, useRef, useState } from "react";
import type { HomeTaskApprovalPart } from "../../types";
import { PARTS_SHOWN, tickIdOf } from "./helpers";

/** The first three parts, then all of them once "Show N more" is pressed.
 *  Focus moves to the first part that came into view, since the button
 *  that held it goes away. */
export function usePartsShown(cardId: string, parts: HomeTaskApprovalPart[]) {
  const [isAll, setIsAll] = useState(false);
  const focusNext = useRef(false);
  const hidden = isAll ? 0 : Math.max(0, parts.length - PARTS_SHOWN);
  const next = parts[PARTS_SHOWN];

  useEffect(() => {
    if (!isAll || !focusNext.current || !next) return;
    focusNext.current = false;
    document.getElementById(tickIdOf(cardId, next.id))?.focus();
  }, [isAll, cardId, next]);

  function showAll() {
    focusNext.current = true;
    setIsAll(true);
  }

  return {
    parts: hidden > 0 ? parts.slice(0, PARTS_SHOWN) : parts,
    hidden,
    showAll,
  };
}

import { useEffect, useRef, type FocusEvent, type KeyboardEvent } from "react";

import { isKey } from "@/lib/keyboard";

interface Args {
  isField: boolean;
  value: string[];
  onValuesChange: (value: string[]) => void;
  inputValue: string;
  activeIndex: number;
  setActiveIndex: (index: number) => void;
  open: boolean;
  setOpen: (open: boolean) => void;
  isRightToLeft: boolean;
}

/** How the `field` variant opens, closes and answers keys. Its list is in the
 *  page's flow, so closing it moves what is under it. */
export function useFieldBehaviour({
  isField,
  value,
  onValuesChange,
  inputValue,
  activeIndex,
  setActiveIndex,
  open,
  setOpen,
  isRightToLeft,
}: Args) {
  const isPressing = useRef(false);
  const hasLeft = useRef(false);

  // A press outside takes the focus before it is a click. Closing right then
  // would move the pressed button away, and the click would miss it: the list
  // closes once the press is over.
  // The same goes for a marked chip: with the mark, the chips past two lines
  // go too.
  const isWatching = isField && (open || activeIndex !== -1);
  useEffect(() => {
    if (!isWatching) return;
    let closing: ReturnType<typeof setTimeout> | undefined;

    function leave() {
      setActiveIndex(-1);
      setOpen(false);
    }

    function startPress() {
      isPressing.current = true;
    }

    function endPress() {
      isPressing.current = false;
      clearTimeout(closing);
      closing = setTimeout(() => {
        if (hasLeft.current) leave();
      });
    }

    document.addEventListener("mousedown", startPress, true);
    document.addEventListener("mouseup", endPress, true);
    document.addEventListener("dragend", endPress, true);
    // Let go where the page doesn't hear it.
    document.addEventListener("pointercancel", endPress, true);
    window.addEventListener("blur", endPress);
    return () => {
      isPressing.current = false;
      clearTimeout(closing);
      document.removeEventListener("mousedown", startPress, true);
      document.removeEventListener("mouseup", endPress, true);
      document.removeEventListener("dragend", endPress, true);
      document.removeEventListener("pointercancel", endPress, true);
      window.removeEventListener("blur", endPress);
    };
  }, [isWatching, setActiveIndex, setOpen]);

  function handleFocus() {
    hasLeft.current = false;
  }

  function handleBlur(event: FocusEvent<HTMLElement>) {
    if (event.currentTarget.contains(event.relatedTarget)) return;
    hasLeft.current = true;
    if (isPressing.current) return;
    setActiveIndex(-1);
    setOpen(false);
  }

  function removeActive() {
    onValuesChange(value.filter((_, index) => index !== activeIndex));
    setActiveIndex(value.length === 1 ? -1 : Math.max(0, activeIndex - 1));
  }

  function handleKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (isKey(event, "Enter") && activeIndex !== -1) {
      // The keys are on the chip: the list must not tick its row.
      event.preventDefault();
      return;
    }
    if (isKey(event, "ArrowDown", "ArrowUp", "Enter")) setOpen(true);
    else if (isKey(event, "Escape")) {
      if (activeIndex === -1) setOpen(false);
      else setActiveIndex(-1);
    }

    // With text in the field, these keys are for the text.
    if (inputValue !== "" || value.length === 0) return;
    const last = value.length - 1;
    if (isKey(event, "Backspace", "Delete")) {
      // The first press shows which one goes, the second takes it off.
      if (activeIndex === -1) setActiveIndex(last);
      else removeActive();
    } else if (isKey(event, isRightToLeft ? "ArrowRight" : "ArrowLeft")) {
      setActiveIndex(activeIndex === -1 ? last : Math.max(0, activeIndex - 1));
    } else if (isKey(event, isRightToLeft ? "ArrowLeft" : "ArrowRight")) {
      setActiveIndex(
        activeIndex === -1 || activeIndex === last ? -1 : activeIndex + 1,
      );
    }
  }

  return {
    onFocus: handleFocus,
    onBlur: handleBlur,
    onKeyDown: handleKeyDown,
  };
}

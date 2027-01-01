"use client";

import { useEffect, useRef, useState } from "react";

export function useCompanyAbout() {
  const textRef = useRef<HTMLDivElement>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [isCut, setIsCut] = useState(false);

  useEffect(() => {
    const element = textRef.current;
    if (!element || isOpen) return;
    const measure = () =>
      setIsCut(element.scrollHeight > element.clientHeight + 1);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [isOpen]);

  return { textRef, isOpen, isCut, toggle: () => setIsOpen(!isOpen) };
}

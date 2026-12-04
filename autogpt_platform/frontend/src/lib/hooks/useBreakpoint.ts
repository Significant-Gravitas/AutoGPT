import { useSyncExternalStore } from "react";

export type Breakpoint = "base" | "sm" | "md" | "lg" | "xl" | "2xl";

// Explicitly maps to tailwind breakpoints
const breakpoints: Record<Breakpoint, number> = {
  base: 0,
  sm: 640,
  md: 768,
  lg: 1024,
  xl: 1280,
  "2xl": 1536,
};

function getBreakpoint(width: number): Breakpoint {
  if (width < breakpoints.sm) return "base";
  if (width < breakpoints.md) return "sm";
  if (width < breakpoints.lg) return "md";
  if (width < breakpoints.xl) return "lg";
  if (width < breakpoints["2xl"]) return "xl";
  return "2xl";
}

function subscribe(onResize: () => void) {
  window.addEventListener("resize", onResize);
  return () => window.removeEventListener("resize", onResize);
}

// The server can't measure the screen, so it renders for a large one and a
// page takes the real breakpoint once it hydrates. Anything mounted after
// that starts on the real one.
export function useBreakpoint(): Breakpoint {
  return useSyncExternalStore(
    subscribe,
    () => getBreakpoint(window.innerWidth),
    () => "lg",
  );
}

export function isLargeScreen(bp: Breakpoint) {
  if (bp === "sm") return false;
  if (bp === "md") return false;
  if (bp === "lg") return true;
  if (bp === "xl") return true;
  if (bp === "2xl") return true;
  return false;
}

import { useBreakpoint } from "@/lib/hooks/useBreakpoint";

/** Where lists of teams open as a drawer. */
export function useIsPhone() {
  const breakpoint = useBreakpoint();
  return breakpoint === "base" || breakpoint === "sm";
}

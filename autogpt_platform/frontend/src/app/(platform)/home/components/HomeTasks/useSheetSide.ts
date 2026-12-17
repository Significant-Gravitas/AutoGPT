import { useBreakpoint } from "@/lib/hooks/useBreakpoint";

/** Home's sheets rise from the bottom on a phone, where a thumb reaches,
 *  and slide in from the right on anything wider. */
export function useSheetSide() {
  const isPhone = useBreakpoint() === "base";
  return { side: isPhone ? ("bottom" as const) : ("right" as const), isPhone };
}

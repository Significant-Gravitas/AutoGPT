const FOOTER_SELECTOR =
  '[data-slot="dialog-footer"], [data-slot="drawer-footer"]';
const SAME_HEIGHT_PX = 2;
const FOLLOW_WINDOW_MS = 50;
const FOLLOW_AFTER_CHANGES = 3;
const WINDOW_RESIZE_QUIET_MS = 200;
const END_TOLERANCE_PX = 48;

export function isSameHeight(a: number, b: number) {
  return Math.abs(a - b) < SAME_HEIGHT_PX;
}

interface StreakArgs {
  streak: number;
  now: number;
  lastChangeAt: number;
}

// How many changes have come one frame after another.
export function nextStreak({ streak, now, lastChangeAt }: StreakArgs) {
  return now - lastChangeAt < FOLLOW_WINDOW_MS ? streak + 1 : 1;
}

interface FollowArgs {
  streak: number;
  sinceWindowResize: number;
  prefersReducedMotion: boolean;
  from: number;
  to: number;
}

// The dialog follows its content exactly, with no easing of its own, when the
// content is already moving frame by frame (a child animating its own height,
// a textarea being dragged), when the window is being resized, and when the
// user asked for less motion.
export function shouldFollow(args: FollowArgs) {
  return (
    args.prefersReducedMotion ||
    args.streak >= FOLLOW_AFTER_CHANGES ||
    args.sinceWindowResize < WINDOW_RESIZE_QUIET_MS ||
    isSameHeight(args.from, args.to)
  );
}

// Held by its limits, never by `height`: a set height would make the dialog a
// definite size for the change, and content sized in percentages would reflow.
export function heightKeyframes(from: number, to: number): Keyframe[] {
  const property = to > from ? "maxHeight" : "minHeight";
  return [{ [property]: `${from}px` }, { [property]: `${to}px` }];
}

// The footers to keep on the dialog's bottom edge: those that end the content
// as it is laid out now. One inside a view that is leaving is out of the flow
// and stays where it was.
export function footersAtTheEnd(popup: HTMLElement, viewport: HTMLElement) {
  const end = viewport.lastElementChild?.getBoundingClientRect().bottom;
  if (end === undefined) return [];
  return Array.from(
    popup.querySelectorAll<HTMLElement>(FOOTER_SELECTOR),
  ).filter((footer) => {
    const gap = end - footer.getBoundingClientRect().bottom;
    return (
      gap > -SAME_HEIGHT_PX &&
      gap <= END_TOLERANCE_PX &&
      isInFlow(footer, viewport)
    );
  });
}

function isInFlow(element: HTMLElement, root: HTMLElement) {
  for (
    let node: HTMLElement | null = element;
    node && node !== root;
    node = node.parentElement
  ) {
    const { position } = getComputedStyle(node);
    if (position === "absolute" || position === "fixed") return false;
  }
  return true;
}

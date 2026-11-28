// The route crawl's phone check. Once a page has loaded cleanly, the crawl
// turns its tab phone-sized and reads, in the page, whether the page still
// fits the screen and whether every control on it shows whole. Nothing else
// looks at a phone-sized viewport, so layout bugs there shipped unnoticed
// (#17490).
//
// Nothing here imports @playwright/test at run time: route-crawl.ts runs it.

/** A phone's screen (an iPhone 12 to 15), in CSS pixels. */
export const PHONE_VIEWPORT = { width: 390, height: 844 };

/** What readPhoneLayout reads in the page. Every length is in CSS pixels. */
export interface PhoneLayout {
  screenWidth: number;
  /** How wide the page's content is: wider than the screen, it scrolls
   *  sideways. */
  contentWidth: number;
  /** The outermost boxes, or runs of text, past the screen's right edge
   *  that widen the page, widest first. */
  widening: Widening[];
  /** Every visible control the screen, or a box around it, cuts off. Each
   *  is a problem of its own, so a pin can match each one. */
  cutOff: CutOff[];
}

export interface Widening {
  what: string;
  right: number;
}

export interface CutOff {
  what: string;
  /** "the screen", or the box that cuts the control off. */
  by: string;
  side: "left" | "right" | "top" | "bottom";
  /** Where the control spans, and where `by` shows, along that side's axis. */
  spans: [number, number];
  shows: [number, number];
}

export interface PhoneReadOptions {
  /** How far a box may stick out before it counts: layout rounds. */
  tolerance: number;
  /** The window property the read keeps what it found in, for
   *  markPhoneFindings. */
  keepAs: string;
}

export const PHONE_READ_OPTIONS: PhoneReadOptions = {
  tolerance: 1,
  keepAs: "__routeCrawlPhoneFindings",
};

/** The page's problems at phone width, worded as the crawl words them. */
export function phoneLayoutProblems(
  layout: PhoneLayout,
  { tolerance }: PhoneReadOptions = PHONE_READ_OPTIONS,
) {
  const at = `at ${layout.screenWidth} px wide`;
  const problems: string[] = [];
  if (layout.contentWidth > layout.screenWidth + tolerance) {
    const scrolls = `${at} it scrolls sideways to ${layout.contentWidth} px`;
    if (layout.widening.length === 0) problems.push(scrolls);
    for (const { what, right } of layout.widening) {
      problems.push(`${scrolls}: ${what} reaches ${right} px`);
    }
  }
  for (const { what, by, side, spans, shows } of layout.cutOff) {
    const axis = side === "left" || side === "right" ? "across" : "down";
    problems.push(
      `${at} its ${what} is cut off on the ${side}, by ${by}: ` +
        `it spans ${spans[0]} to ${spans[1]} px ${axis}, and ` +
        `${by === "the screen" ? "the screen" : "that box"} shows ${shows[0]} to ${shows[1]} px`,
    );
  }
  return problems;
}

/**
 * Reads the page's layout at the size it is now. Runs in the page, so it
 * uses nothing from this file.
 *
 * A control counts when a person can see it: not hidden by CSS or opacity,
 * not aria-hidden or inert, and over 1 px each way. It is cut off when it
 * pokes out of the screen sideways, or out of a box around it that clips its
 * overflow, past where scrolling that box can reach. One that is off the
 * screen but can still be tabbed to counts too: that's an accessibility bug
 * as well. Not counted:
 * - what a person can scroll to: a control in a box that really scrolls (a
 *   strip of chips, a wide table, a chat) counts only if no scroll position
 *   shows it whole inside what that box, and the boxes outside it, show;
 * - a control on a carousel's slide: slides wait outside the carousel's
 *   frame until they're shown;
 * - what a box truncating its text with an ellipsis or a line clamp hides of
 *   an inline control, such as a link in that text: that cut is the design.
 */
export function readPhoneLayout({
  tolerance,
  keepAs,
}: PhoneReadOptions): PhoneLayout {
  const CONTROLS =
    'a[href], button, input:not([type="hidden"]), select, textarea, [role="button"]';
  const screenWidth = window.innerWidth;
  const contentWidth = document.documentElement.scrollWidth;
  const styles = new Map<Element, CSSStyleDeclaration>();

  function styleOf(element: Element) {
    let style = styles.get(element);
    if (!style) {
      style = getComputedStyle(element);
      styles.set(element, style);
    }
    return style;
  }

  // Whether a box is the containing block of a fixed descendant (a
  // transform, filter or containment makes it one), or of an absolute one.
  function holdsFixed(style: CSSStyleDeclaration) {
    const set = (property: string) => {
      const value = style.getPropertyValue(property);
      return value !== "" && value !== "none";
    };
    return (
      [
        "transform",
        "translate",
        "rotate",
        "scale",
        "perspective",
        "filter",
        "backdrop-filter",
      ].some(set) ||
      /paint|layout|strict|content/.test(style.contain) ||
      /transform|translate|rotate|scale|perspective|filter/.test(
        style.willChange,
      ) ||
      /size/.test(style.getPropertyValue("container-type"))
    );
  }

  function holdsAbsolute(style: CSSStyleDeclaration) {
    return style.position !== "static" || holdsFixed(style);
  }

  // The ancestors whose overflow applies to the element, nearest first:
  // overflow clips only what its box contains, so an absolute box skips
  // static ancestors and a fixed one all but a transformed one. body's and
  // html's overflow are the screen's. `fixed`: the chain ends in a box fixed
  // to the screen, which scrolls with nothing.
  function clippingChain(element: Element) {
    const chain: Element[] = [];
    let position = styleOf(element).position;
    for (
      let ancestor = element.parentElement;
      ancestor && ancestor !== document.body;
      ancestor = ancestor.parentElement
    ) {
      const style = styleOf(ancestor);
      if (style.display === "contents") continue;
      if (position === "fixed" && !holdsFixed(style)) continue;
      if (position === "absolute" && !holdsAbsolute(style)) continue;
      chain.push(ancestor);
      position = style.position;
    }
    return { chain, fixed: position === "fixed" };
  }

  // overflow doesn't apply to an inline box. "visible" is the only value
  // that doesn't clip: a scroll box clips too, past what it scrolls to.
  function clipsX(element: Element) {
    const style = styleOf(element);
    return style.display !== "inline" && style.overflowX !== "visible";
  }

  function clipsY(element: Element) {
    const style = styleOf(element);
    return style.display !== "inline" && style.overflowY !== "visible";
  }

  function scrolls(value: string) {
    return value === "auto" || value === "scroll";
  }

  // overflow-y: auto makes overflow-x compute to auto too, so a box that
  // scrolls down has overflow-x: auto. Only one with more content than width
  // really scrolls sideways, and only one with more than its height down.
  function scrollsSideways(element: Element) {
    return (
      clipsX(element) &&
      scrolls(styleOf(element).overflowX) &&
      element.scrollWidth > element.clientWidth + tolerance
    );
  }

  function scrollsDown(element: Element) {
    return (
      clipsY(element) &&
      scrolls(styleOf(element).overflowY) &&
      element.scrollHeight > element.clientHeight + tolerance
    );
  }

  // A box that truncates its text clips it by design, and any inline link
  // in that text with it.
  function truncatesText(element: Element) {
    const style = styleOf(element);
    return (
      style.textOverflow === "ellipsis" ||
      !/^(none|)$/.test(style.getPropertyValue("-webkit-line-clamp"))
    );
  }

  function round(value: number) {
    return Math.round(value);
  }

  function nameOf(element: Element) {
    const label =
      element.getAttribute("aria-label") ||
      element.getAttribute("title") ||
      element.getAttribute("placeholder") ||
      (element instanceof HTMLElement ? element.innerText : "") ||
      element.textContent ||
      "";
    const name = label.replace(/\s+/g, " ").trim();
    return name.length > 40 ? `${name.slice(0, 39)}…` : name;
  }

  // The element as a selector would find it: a test id, an id that isn't
  // made by React's useId (as "_R_1_" and "radix-_R_1_" are), a data-slot,
  // or its first classes. A control's name, or a box's text when only its
  // classes tell it apart, follows. A box with none of these is named by the
  // box it's in.
  function describe(element: Element, isControl = false): string {
    const tag = element.tagName.toLowerCase();
    const testID = element.getAttribute("data-testid");
    const slot = element.getAttribute("data-slot");
    const id =
      /^[A-Za-z][\w-]*$/.test(element.id) && !/_[Rr]_/.test(element.id)
        ? element.id
        : "";
    const selector = testID
      ? `${tag}[data-testid="${testID}"]`
      : id
        ? `${tag}#${id}`
        : slot
          ? `${tag}[data-slot="${slot}"]`
          : "";
    const classes = Array.from(element.classList).slice(0, 3);
    const name = isControl || !selector ? nameOf(element) : "";
    const parent = element.parentElement;
    if (!selector && classes.length === 0 && !name && parent) {
      if (parent !== document.body) return `${tag} in ${describe(parent)}`;
    }
    const found = selector || [tag, ...classes].join(".");
    return name ? `${found} "${name}"` : found;
  }

  // Whether the element's overflow reaches the page, so widens it: no box
  // around it clips it sideways, and it isn't fixed to the screen.
  function widensPage(element: Element) {
    const { chain, fixed } = clippingChain(element);
    return !fixed && !chain.some(clipsX);
  }

  // The outermost boxes past the screen's right edge that widen the page:
  // where the page first overflows. Text that runs past its own box, such
  // as a long link, widens the page too; it's read only when no box does.
  function readWidening() {
    if (contentWidth <= screenWidth + tolerance) return [];
    const edge = screenWidth + tolerance;
    const past = new Map<Element, number>();
    for (const element of [
      document.body,
      ...document.body.querySelectorAll("*"),
    ]) {
      const box = element.getBoundingClientRect();
      if (box.right <= edge || (box.width === 0 && box.height === 0)) continue;
      if (widensPage(element)) past.set(element, box.right);
    }
    if (past.size === 0) {
      const walker = document.createTreeWalker(
        document.body,
        NodeFilter.SHOW_TEXT,
      );
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const parent = node.parentElement;
        if (!parent || !node.textContent?.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const right = range.getBoundingClientRect().right;
        if (right <= edge || !widensPage(parent)) continue;
        past.set(parent, Math.max(right, past.get(parent) ?? 0));
      }
    }
    return [...past]
      .filter(([element]) => {
        for (let up = element.parentElement; up; up = up.parentElement) {
          if (past.has(up)) return false;
        }
        return true;
      })
      .sort(([, a], [, b]) => b - a);
  }

  // The box a clipping element shows its content in, its padding box, in
  // the control's coordinates: getBoundingClientRect includes a transform,
  // which clientWidth and the borders leave out.
  function clipBox(element: Element) {
    const box = element.getBoundingClientRect();
    const sized = element instanceof HTMLElement ? element : null;
    const scaleX = sized?.offsetWidth ? box.width / sized.offsetWidth : 1;
    const scaleY = sized?.offsetHeight ? box.height / sized.offsetHeight : 1;
    const left = box.left + element.clientLeft * scaleX;
    const top = box.top + element.clientTop * scaleY;
    return {
      left,
      top,
      right: left + element.clientWidth * scaleX,
      bottom: top + element.clientHeight * scaleY,
    };
  }

  function isVisible(control: Element) {
    return (
      control.checkVisibility({
        checkOpacity: true,
        checkVisibilityCSS: true,
      }) && !control.closest('[aria-hidden="true"], [inert]')
    );
  }

  // Text truncation cuts an inline control by design, such as a link in the
  // text. A block-level one it clips as any box does.
  function isInline(control: Element) {
    return styleOf(control).display.startsWith("inline");
  }

  // The part of the control a person can see: for an inline control, what
  // the boxes truncating its text show of it. Null when that is 1 px or
  // less either way.
  function shownPart(control: Element, chain: Element[]) {
    let { left, right, top, bottom } = control.getBoundingClientRect();
    if (isInline(control)) {
      for (const ancestor of chain.filter(truncatesText)) {
        const clip = clipBox(ancestor);
        left = Math.max(left, clip.left);
        right = Math.min(right, clip.right);
        top = Math.max(top, clip.top);
        bottom = Math.min(bottom, clip.bottom);
      }
    }
    return right - left > 1 && bottom - top > 1
      ? { left, right, top, bottom }
      : null;
  }

  const AXES = {
    across: {
      start: "left",
      end: "right",
      clips: clipsX,
      scrollsAlong: scrollsSideways,
      scrolled: (element: Element) => element.scrollLeft,
      range: (element: Element) => element.scrollWidth - element.clientWidth,
    },
    down: {
      start: "top",
      end: "bottom",
      clips: clipsY,
      scrollsAlong: scrollsDown,
      scrolled: (element: Element) => element.scrollTop,
      range: (element: Element) => element.scrollHeight - element.clientHeight,
    },
  } as const;

  type Box = Record<"left" | "right" | "top" | "bottom", number>;

  // Where the boxes around the control, or the screen across, cut it off
  // along one axis; null when nothing does. Boxes between the control and
  // the nearest box that really scrolls that way move with it, so each cuts
  // off what lies past its edges: a scroll box with nothing to scroll that
  // way too, as overflow before its start can't be scrolled to. Scrolling
  // that nearest box moves the control within its scroll range, so past it
  // the control is cut off only when no scroll shows it whole inside what
  // that box, and each box (and across, the screen) outside it, show.
  function cutAlong(
    axis: keyof typeof AXES,
    control: Element,
    chain: Element[],
    box: Box,
  ): Omit<CutOff, "what"> | null {
    const { start, end, clips, scrollsAlong, scrolled, range } = AXES[axis];
    const spans: [number, number] = [round(box[start]), round(box[end])];
    const inline = isInline(control);
    const clipping = (element: Element) =>
      clips(element) && !(inline && truncatesText(element));
    const scroller = chain.findIndex(scrollsAlong);
    const screen = axis === "across" ? { lo: 0, hi: screenWidth } : null;
    function cut(by: string, side: string, lo: number, hi: number) {
      return {
        by,
        side: side as CutOff["side"],
        spans,
        shows: [round(lo), round(hi)] as [number, number],
      };
    }
    if (scroller === -1 && screen) {
      if (box[start] < screen.lo - tolerance) {
        return cut("the screen", start, screen.lo, screen.hi);
      }
      if (box[end] > screen.hi + tolerance) {
        return cut("the screen", end, screen.lo, screen.hi);
      }
    }
    const inner = scroller === -1 ? chain : chain.slice(0, scroller);
    for (const ancestor of inner.filter(clipping)) {
      const clip = clipBox(ancestor);
      if (box[start] < clip[start] - tolerance) {
        return cut(describe(ancestor), start, clip[start], clip[end]);
      }
      if (box[end] > clip[end] + tolerance) {
        return cut(describe(ancestor), end, clip[start], clip[end]);
      }
    }
    if (scroller === -1) return null;
    const scrollBox = chain[scroller];
    const at = scrolled(scrollBox);
    const furthest = range(scrollBox);
    const windows: { by: Element | null; lo: number; hi: number }[] = [
      scrollBox,
      ...chain.slice(scroller + 1).filter(clipping),
    ].map((element) => {
      const clip = clipBox(element);
      return { by: element, lo: clip[start], hi: clip[end] };
    });
    if (screen) windows.push({ by: null, ...screen });
    let lo = -Infinity;
    let hi = Infinity;
    for (const window of windows) {
      lo = Math.max(lo, window.lo);
      hi = Math.min(hi, window.hi);
      // How much further the box must scroll to bring the control's end
      // inside, and how much at most to keep its start inside.
      const atLeast = box[end] - hi;
      const atMost = box[start] - lo;
      if (
        Math.max(atLeast, -at) >
        Math.min(atMost, furthest - at) + tolerance
      ) {
        const by = window.by ? describe(window.by) : "the screen";
        return cut(by, atMost < -at ? start : end, lo, hi);
      }
    }
    return null;
  }

  // Where the screen, or a box around the control, cuts it off; null when
  // nothing does.
  function cutOffOf(control: Element): Omit<CutOff, "what"> | null {
    if (!isVisible(control)) return null;
    if (control.closest('[aria-roledescription="slide"]')) return null;
    const { chain } = clippingChain(control);
    const box = shownPart(control, chain);
    if (!box) return null;
    return (
      cutAlong("across", control, chain, box) ??
      cutAlong("down", control, chain, box)
    );
  }

  const widening = readWidening();
  const cutOff: { control: Element; cut: Omit<CutOff, "what"> }[] = [];
  for (const control of document.querySelectorAll(CONTROLS)) {
    const cut = cutOffOf(control);
    if (cut) cutOff.push({ control, cut });
  }
  Object.assign(window, {
    [keepAs]: [
      ...cutOff.map(({ control }) => control),
      ...widening.map(([element]) => element),
    ],
  });
  return {
    screenWidth,
    contentWidth,
    widening: widening.map(([element, right]) => ({
      what: describe(element),
      right: round(right),
    })),
    cutOff: cutOff.map(({ control, cut }) => ({
      what: describe(control, true),
      ...cut,
    })),
  };
}

/**
 * Outlines what readPhoneLayout found and scrolls down to the first of it,
 * for a screenshot. Runs in the page.
 */
export function markPhoneFindings({ keepAs, tolerance }: PhoneReadOptions) {
  const found = (window as unknown as Record<string, Element[] | undefined>)[
    keepAs
  ];
  for (const element of found ?? []) {
    if (element instanceof HTMLElement || element instanceof SVGElement) {
      element.style.setProperty("outline", "2px solid red", "important");
      element.style.setProperty("outline-offset", "-2px", "important");
    }
  }
  const first = found?.[0];
  if (!first) return;
  const before = new Map<Element, number>();
  for (let box = first.parentElement; box; box = box.parentElement) {
    before.set(box, box.scrollLeft);
  }
  first.scrollIntoView({ block: "center", inline: "nearest" });
  // scrollIntoView scrolls a box that clips its overflow sideways too, which
  // a person can't: each goes back to where it was. One that really scrolls
  // sideways keeps what scrollIntoView showed, as a person can scroll it.
  for (const [box, left] of before) {
    const { overflowX } = getComputedStyle(box);
    const scrollable =
      (overflowX === "auto" || overflowX === "scroll") &&
      box.scrollWidth > box.clientWidth + tolerance;
    if (!scrollable) box.scrollLeft = left;
  }
}

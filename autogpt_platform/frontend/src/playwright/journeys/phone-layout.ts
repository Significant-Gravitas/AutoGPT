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
 * - what a box that scrolls sideways (a strip of chips, a wide table), and
 *   the boxes and screen outside it, hide across, and what a box that
 *   scrolls down, and the boxes outside it, hide down: a person scrolls to
 *   it. A box inside that one can still cut a control off;
 * - a control on a carousel's slide: slides wait outside the carousel's
 *   frame until they're shown;
 * - what a box truncating its text with an ellipsis or a line clamp hides of
 *   a link in that text: that cut is the design.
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

  // The box a clipping element shows its content in: its padding box.
  function clipBox(element: Element) {
    const box = element.getBoundingClientRect();
    const left = box.left + element.clientLeft;
    const top = box.top + element.clientTop;
    return {
      left,
      top,
      right: left + element.clientWidth,
      bottom: top + element.clientHeight,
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

  // The part of the control a person can see: what the boxes truncating its
  // text show of it, as what they hide is cut by design. Null when that is
  // 1 px or less either way.
  function shownPart(control: Element, chain: Element[]) {
    const box = control.getBoundingClientRect();
    let { left, right, top, bottom } = box;
    for (const ancestor of chain.filter(truncatesText)) {
      const clip = clipBox(ancestor);
      left = Math.max(left, clip.left);
      right = Math.min(right, clip.right);
      top = Math.max(top, clip.top);
      bottom = Math.min(bottom, clip.bottom);
    }
    return right - left > 1 && bottom - top > 1
      ? { left, right, top, bottom }
      : null;
  }

  // Where the screen, or a box around the control, cuts it off; null when
  // nothing does.
  function cutOffOf(control: Element): Omit<CutOff, "what"> | null {
    if (!isVisible(control)) return null;
    if (control.closest('[aria-roledescription="slide"]')) return null;
    const { chain } = clippingChain(control);
    const box = shownPart(control, chain);
    if (!box) return null;
    // Scrolling the nearest box that scrolls sideways brings any part of the
    // control into view across, past that box and whatever is outside it;
    // the nearest box that scrolls down does the same down. Any other box
    // that clips, a scroll box with nothing to scroll that way included,
    // cuts off what lies past its edges, as overflow before a scroll box's
    // start can't be scrolled to.
    const sideways = chain.findIndex(scrollsSideways);
    const downwards = chain.findIndex(scrollsDown);
    const across: [number, number] = [round(box.left), round(box.right)];
    const down: [number, number] = [round(box.top), round(box.bottom)];
    if (
      sideways === -1 &&
      (box.left < -tolerance || box.right > screenWidth + tolerance)
    ) {
      return {
        by: "the screen",
        side: box.left < -tolerance ? "left" : "right",
        spans: across,
        shows: [0, screenWidth],
      };
    }
    for (const [index, ancestor] of chain.entries()) {
      if (truncatesText(ancestor)) continue;
      const clip = clipBox(ancestor);
      const showsAcross: [number, number] = [
        round(clip.left),
        round(clip.right),
      ];
      const showsDown: [number, number] = [round(clip.top), round(clip.bottom)];
      const by = describe(ancestor);
      if (clipsX(ancestor) && (sideways === -1 || index < sideways)) {
        if (box.left < clip.left - tolerance) {
          return { by, side: "left", spans: across, shows: showsAcross };
        }
        if (box.right > clip.right + tolerance) {
          return { by, side: "right", spans: across, shows: showsAcross };
        }
      }
      if (clipsY(ancestor) && (downwards === -1 || index < downwards)) {
        if (box.top < clip.top - tolerance) {
          return { by, side: "top", spans: down, shows: showsDown };
        }
        if (box.bottom > clip.bottom + tolerance) {
          return { by, side: "bottom", spans: down, shows: showsDown };
        }
      }
    }
    return null;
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
export function markPhoneFindings({ keepAs }: PhoneReadOptions) {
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
  first.scrollIntoView({ block: "center", inline: "nearest" });
  // Back to the left edge, as a person sees the page: a box that clips its
  // overflow scrolls sideways for scrollIntoView, but never for them.
  for (let box = first.parentElement; box; box = box.parentElement) {
    box.scrollLeft = 0;
  }
}

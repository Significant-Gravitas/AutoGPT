// How many characters before the extension a `middle` cut keeps in view.
const KEPT_BEFORE_EXTENSION = 3;
const LONGEST_EXTENSION = 6;

let cachedSegmenter: Intl.Segmenter | null = null;

// One segmenter for every name on the page, made on first use.
function getSegmenter() {
  if (typeof Intl === "undefined" || typeof Intl.Segmenter !== "function") {
    return null;
  }
  cachedSegmenter ??= new Intl.Segmenter(undefined, {
    granularity: "grapheme",
  });
  return cachedSegmenter;
}

/** A name as the characters a reader sees, so a cut never lands inside an
 *  emoji or between a letter and its accent. */
function toCharacters(text: string): string[] {
  const segmenter = getSegmenter();
  if (segmenter) {
    return Array.from(segmenter.segment(text), (part) => part.segment);
  }
  // Without a segmenter: a base character with the marks that combine onto
  // it, so an accent is never parted from its letter.
  return text.match(/\P{M}\p{M}*|\p{M}+/gu) ?? [];
}

/** Splits a file name into the part that may be cut and the end that stays:
 *  "quarterly-report-final.png" gives "quarterly-report-fi" and "nal.png".
 *  An extension is what follows the last dot when it is short; a name whose
 *  stem is too short to cut gives `null`. */
export function splitForMiddle(name: string) {
  const characters = toCharacters(name);
  const dot = characters.lastIndexOf(".");
  const hasExtension =
    dot > 0 && characters.length - dot - 1 <= LONGEST_EXTENSION;
  const stemEnd = hasExtension ? dot : characters.length;
  const cut = stemEnd - KEPT_BEFORE_EXTENSION;
  if (cut <= 0) return null;
  return {
    head: characters.slice(0, cut).join(""),
    tail: characters.slice(cut).join(""),
  };
}

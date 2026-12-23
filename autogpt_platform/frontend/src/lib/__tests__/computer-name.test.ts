import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { plainComputerName } from "../computer-name";

// The rule for which names the approval page shows has two copies: the
// page's (computer-name.ts), which decides, and the program's
// (local_executor's computer_name.py), by which a name the page would not
// show is left out of the page's address. The names below are read by a test
// on each side (the other is local_executor/tests/test_computer_name.py), so
// a rule changed on one side alone fails one of them.

type Part = string | number | [number, string | number];

interface Sample {
  name: Part[];
  shown: boolean;
  as?: string;
  why: string;
}

const SAMPLES = join(
  process.cwd(),
  "src",
  "lib",
  "__tests__",
  "computer-name-samples.json",
);
const { names } = JSON.parse(readFileSync(SAMPLES, "utf8")) as {
  names: Sample[];
};

// Text, a character by its code point, or a count and a part to repeat.
function written(part: Part): string {
  if (typeof part === "string") return part;
  if (typeof part === "number") return String.fromCodePoint(part);
  const [times, repeated] = part;
  return written(repeated).repeat(times);
}

function given(sample: Sample) {
  return sample.name.map(written).join("");
}

describe("the names the approval page shows", () => {
  it("are read from the file the program's test reads too", () => {
    expect(names.length).toBeGreaterThan(100);
    expect(names.filter((sample) => sample.shown).length).toBeGreaterThan(20);
    // The names the product owner listed, which must go on being shown.
    const shown = names.filter((sample) => sample.shown).map(given);
    expect(shown).toEqual(
      expect.arrayContaining([
        "nt-mbp",
        "DESKTOP-4F7K2Q9",
        "Nicks-MacBook-Pro.local",
        `Nicholas${String.fromCodePoint(0x2019)}s MacBook Pro (2)`,
        "Nick's PC",
        "R&D-laptop #2",
      ]),
    );
  });

  it.each(names.filter((sample) => sample.shown))("shows $why", (sample) => {
    expect(plainComputerName(given(sample))).toBe(sample.as ?? given(sample));
  });

  it.each(names.filter((sample) => !sample.shown))(
    "does not show $why",
    (sample) => {
      expect(plainComputerName(given(sample))).toBe(null);
    },
  );
});

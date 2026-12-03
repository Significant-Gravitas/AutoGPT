import { describe, expect, it } from "vitest";
import { parseExactJSON } from "./exact-json";
import { isUnsafeIntegerText } from "./integer-input";

describe("parseExactJSON", () => {
  it.each([
    ["9007199254740993", "9007199254740993"],
    ["-9007199254740993", "-9007199254740993"],
    ["9223372036854775807", "9223372036854775807"],
    ["-9223372036854775808", "-9223372036854775808"],
    // A number holds 10^21 exactly, but writes it as 1e+21.
    ["1000000000000000000000", "1000000000000000000000"],
    ["1" + "0".repeat(400), "1" + "0".repeat(400)],
  ])("keeps the integer %s as its digits", (text, digits) => {
    expect(parseExactJSON(text)).toBe(digits);
    expect(parseExactJSON(`[${text}]`)).toEqual([digits]);
    expect(parseExactJSON(`{"n": ${text}}`)).toEqual({ n: digits });
  });

  it.each([
    "9007199254740991",
    "-9007199254740991",
    // Past 2^53, but held exactly: a number round-trips these unchanged, so
    // a value saved or approved as it came stays the JSON it was.
    "9007199254740992",
    "9007199254740994",
    "-9007199254740994",
    "1000000000000000000",
    "42",
    "-0",
    "1.5",
    "0.30000000000000004",
    "12345678901234567.5",
    "1.2345678901234567e+30",
    "9007199254740993e0",
    "1e400",
  ])("reads %s as the number JSON.parse makes of it", (text) => {
    const [number] = parseExactJSON(`[${text}]`) as unknown[];
    expect(typeof number).toBe("number");
    expect(number).toBe(JSON.parse(text));
  });

  it("leaves the digits in strings and keys as they are", () => {
    const text = String.raw`{"9007199254740993": "id 9007199254740993", "a\"9007199254740993": ["\\", 9007199254740993, "\\\"9007199254740993"]}`;
    expect(parseExactJSON(text)).toEqual({
      "9007199254740993": "id 9007199254740993",
      'a"9007199254740993': ["\\", "9007199254740993", '\\"9007199254740993'],
    });
  });

  it("reads a document spread over lines, with true, false and null", () => {
    const text = `{
      "outputs": {
        "out": [ 9007199254740993 ,-9007199254740993],
        "flags": [true, false, null]
      }
    }`;
    expect(parseExactJSON(text)).toEqual({
      outputs: {
        out: ["9007199254740993", "-9007199254740993"],
        flags: [true, false, null],
      },
    });
  });

  it.each([
    "",
    "{",
    "[9007199254740993,]",
    "[09007199254740993]",
    "[+9007199254740993]",
    "[--9007199254740993]",
    "[9007199254740993 9007199254740993]",
    '["a"9007199254740993]',
    "{9007199254740993: 1}",
    "{9007199254740993\n : 1}",
    '["unterminated 9007199254740993]',
  ])("throws on %j, as JSON.parse does", (text) => {
    expect(() => JSON.parse(text)).toThrow(SyntaxError);
    expect(() => parseExactJSON(text)).toThrow(SyntaxError);
  });

  // The reviver's source text is the engine's own reading of each number, so
  // where it exists (Node 24 does) it says what every number should become.
  it("matches JSON.parse's reviver given each number's source text, over random documents", () => {
    expect(
      JSON.parse("1", (_key, _value, context?: Source) => context?.source),
    ).toBe("1");
    const random = seededRandom(16479);
    for (let i = 0; i < 2000; i++) {
      const text = randomValue(random, 0);
      expect(parseExactJSON(text), text).toEqual(
        JSON.parse(text, (_key, value, context?: Source) =>
          typeof value === "number" &&
          context?.source !== undefined &&
          isUnsafeIntegerText(context.source) &&
          String(value) !== context.source
            ? context.source
            : value,
        ),
      );
    }
  });
});

interface Source {
  source?: string;
}

const NUMBERS = [
  "0",
  "-0",
  "7",
  "9007199254740991",
  "-9007199254740991",
  "9007199254740992",
  "9007199254740993",
  "-9007199254740993",
  "9223372036854775807",
  "18446744073709551615",
  "1000000000000000",
  "10000000000000000",
  "0.1234567890123456789",
  "1234567890123456.5",
  "-1.5e+300",
  "2E-7",
];

const STRING_PIECES = [
  "a",
  " ",
  '"',
  "\\",
  "\n",
  ":",
  ",",
  "{",
  "é",
  String.fromCharCode(0x2028),
  "9007199254740993",
  "-9007199254740993",
  "0.30000000000000004",
];

const WHITESPACE = ["", "", " ", "\n  ", "\t"];

function randomValue(random: () => number, depth: number): string {
  const pick = <T>(items: T[]) => items[Math.floor(random() * items.length)];
  const space = () => pick(WHITESPACE);
  const kind = depth >= 3 ? pick([0, 1, 2]) : pick([0, 0, 1, 2, 3, 4]);
  if (kind === 0) return pick(NUMBERS);
  if (kind === 1) return randomString(random);
  if (kind === 2) return pick(["true", "false", "null"]);
  const count = Math.floor(random() * 4);
  if (kind === 3) {
    const items = Array.from({ length: count }, () =>
      randomValue(random, depth + 1),
    );
    return `[${space()}${items.join(`${space()},${space()}`)}${space()}]`;
  }
  const entries = Array.from(
    { length: count },
    () =>
      `${randomString(random)}${space()}:${space()}${randomValue(random, depth + 1)}`,
  );
  return `{${space()}${entries.join(`${space()},${space()}`)}${space()}}`;
}

function randomString(random: () => number): string {
  const length = Math.floor(random() * 4);
  const pieces = Array.from(
    { length },
    () => STRING_PIECES[Math.floor(random() * STRING_PIECES.length)],
  );
  return JSON.stringify(pieces.join(""));
}

// mulberry32: the same documents on every run.
function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

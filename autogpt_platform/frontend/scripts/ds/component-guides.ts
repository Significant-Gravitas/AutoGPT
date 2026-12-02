/**
 * Checks the usage guides beside components (`atoms/Button/Button.md`). Every
 * `variant=`, `size=`, `shape=` or `tone=` a guide writes in code, outside a
 * fenced block whose info string says `wrong`, must name an option of the
 * component it is written on: `<Tag ...>`'s, or outside a tag the guide's own.
 */
import { basename, dirname } from "node:path";
import type { CatalogFacts, ComponentFacts } from "./component-facts.ts";

type Options = Map<string, Set<string>>;

const FENCE = /^```([^\n]*)\n([\s\S]*?)^```[^\n]*$/gm;
const CODE_SPAN = /`([^`\n]+)`/g;
// `(?<![\w-])` keeps `data-size=` and `iconSize=` from reading as `size=`.
const ATTRIBUTE =
  /(?<![\w-])(variant|size|shape|tone)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
// A tag's text up to its closing `>`, read past the `=>` of an arrow function.
const TAG_END = /^(?:[^=>]|=(?!>)|=>)*/;

function addOptions(options: Options, component: ComponentFacts) {
  for (const [axis, values] of component.guideAxes) {
    const set = options.get(axis) ?? new Set();
    values.forEach((value) => set.add(value));
    options.set(axis, set);
  }
}

/** Each component and `Parent.Part` by name, with its options. */
function optionsByName(facts: CatalogFacts) {
  const byName = new Map<string, Options>();
  for (const unit of facts.units)
    for (const file of unit.files)
      for (const component of file.components) {
        const options: Options = new Map();
        addOptions(options, component);
        byName.set(component.name, options);
        for (const part of component.parts) {
          const partOptions: Options = new Map();
          addOptions(partOptions, part);
          byName.set(`${component.name}.${part.name}`, partOptions);
        }
      }
  return byName;
}

/** Every option of every component and part a unit exports. */
function unitOptions(facts: CatalogFacts, key: string) {
  const unit = facts.units.find((candidate) => candidate.key === key);
  if (!unit) return null;
  const options: Options = new Map();
  for (const file of unit.files)
    for (const component of file.components) {
      addOptions(options, component);
      component.parts.forEach((part) => addOptions(options, part));
    }
  return { name: unit.name, options };
}

/** The code a guide checks: inline code and fenced blocks not marked wrong. */
function checkedCode(markdown: string) {
  const blocks = [...markdown.matchAll(FENCE)]
    .filter(([, info]) => !/\bwrong\b/i.test(info))
    .map(([, , body]) => body);
  const prose = markdown.replace(FENCE, "");
  const spans = [...prose.matchAll(CODE_SPAN)].map(([, code]) => code);
  return [...blocks, ...spans];
}

function attributesIn(text: string, owner: string | null) {
  return [...text.matchAll(ATTRIBUTE)].map(
    ([, axis, double, single]) => [owner, axis, double ?? single] as const,
  );
}

/** `[owner, axis, option]` for each attribute: inside `<Tag ...>` the owner is
 *  Tag; outside any tag it is null, the guide's own component. */
function attributes(code: string) {
  return code.split("<").flatMap((piece, index) => {
    if (index === 0) return attributesIn(piece, null);
    const end = TAG_END.exec(piece)?.[0].length ?? piece.length;
    const tag = piece.match(/^[A-Z][\w.]*/)?.[0];
    return [
      ...(tag ? attributesIn(piece.slice(0, end), tag) : []),
      ...attributesIn(piece.slice(end), null),
    ];
  });
}

/** What each guide, keyed by its unit, names that its components lack. */
export function guideProblems(
  facts: CatalogFacts,
  guides: Record<string, string>,
) {
  const byName = optionsByName(facts);
  return Object.entries(guides).flatMap(([key, markdown]) => {
    const file = `${key}/${basename(key)}.md`;
    const own = unitOptions(facts, key);
    if (!own) return [`${file}: no such component`];
    return checkedCode(markdown).flatMap((code) =>
      attributes(code).flatMap(([tag, axis, option]) => {
        const options = tag ? byName.get(tag) : own.options;
        if (options?.get(axis)?.has(option)) return [];
        return [`${file}: ${tag ?? own.name} has no ${axis}="${option}"`];
      }),
    );
  });
}

/** Guides that are not `<tier>/<Folder>/<Folder>.md` for a component folder. */
export function strayGuides(paths: string[], keys: string[]) {
  return paths
    .filter((path) => {
      const key = dirname(path);
      return !keys.includes(key) || basename(path) !== `${basename(key)}.md`;
    })
    .map((path) => `${path}: not beside a component of that name`);
}

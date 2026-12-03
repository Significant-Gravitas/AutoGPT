/**
 * Reads what COMPONENTS.md says about each shared component from its source,
 * with the TypeScript compiler: the files to import, the components they
 * export and the literal options of each style prop. Nothing is imported or
 * run. scripts/ds/component-catalog.ts turns these facts into the catalog.
 */
import { existsSync, readdirSync, statSync } from "node:fs";
import { basename, extname, join, relative } from "node:path";
import ts from "typescript";

export const TIERS = ["atoms", "molecules", "organisms", "layout"] as const;

/** The props whose options the catalog lists, in this order. */
export const STYLE_AXES = ["variant", "size", "shape", "tone", "density"];

/**
 * Folders whose importers use files the default rule does not find: no file
 * exports a component, or the main import is a hook.
 */
export const ENTRY_OVERRIDES: Record<string, string[]> = {
  "layout/Navbar": [
    "helpers.tsx",
    "components/AccountMenu/AccountMenu.tsx",
    "components/Wallet/Wallet.tsx",
  ],
  "molecules/PlanCard": ["plans.ts", "computePricing.ts", "countries.ts"],
  "molecules/TallyPoup": ["useTallyFeedback.ts", "helpers.tsx"],
  "molecules/Toast": ["use-toast.tsx", "toaster.tsx"],
};

/** Sub-folders that are a component's private parts, not entries. */
export const SKIP_DIRS = new Set([
  "components",
  "__tests__",
  "__legacy__",
  "assets",
  "styles",
  "tokens",
]);

const SOURCE = /\.tsx?$/;
const NOT_SOURCE = /\.(stories|test|fixture)\.tsx?$|\.d\.ts$/;
const STORY = /\.stories\.tsx?$/;
const TONES_FILE = "src/components/styles/tones.ts";

export interface Unit {
  /** `tier/Folder`, or `tier/file` for a loose component file. */
  key: string;
  tier: string;
  name: string;
  /** The folder, or the loose file. */
  path: string;
  hasStory: boolean;
  /** A usage guide, `Folder.md`, sits in the folder. */
  hasGuide: boolean;
}

export interface ComponentFacts {
  name: string;
  /** Compound parts, used as `Name.Part`. */
  parts: ComponentFacts[];
  axes: [string, string[]][];
  /** Each style prop's literal options in any props type, for checking the
   *  guides: `axes` drops a prop that is not a literal in all of them. */
  guideAxes: [string, string[]][];
}

export interface FileFacts {
  /** `@/components/...` without the extension. */
  importPath: string;
  file: string;
  components: ComponentFacts[];
  /** The other value exports, listed only for an overridden folder. */
  values: string[];
}

export interface UnitFacts extends Unit {
  files: FileFacts[];
}

export interface CatalogFacts {
  units: UnitFacts[];
  /** Every name in styles/tones.ts. */
  tones: string[];
}

export function isSource(file: string) {
  return SOURCE.test(file) && !NOT_SOURCE.test(file);
}

function folderUnit(tier: string, name: string, path: string): Unit {
  const hasStory = readdirSync(path).some((file) => STORY.test(file));
  const hasGuide = existsSync(join(path, `${name}.md`));
  return { key: `${tier}/${name}`, tier, name, path, hasStory, hasGuide };
}

function fileUnit(tier: string, dir: string, file: string): Unit {
  const name = basename(file, extname(file));
  const hasStory = readdirSync(dir).some(
    (other) =>
      STORY.test(other) &&
      (other.startsWith(`${name}.`) || other.startsWith(`${name}-`)),
  );
  return {
    key: `${tier}/${name}`,
    tier,
    name,
    path: join(dir, file),
    hasStory,
    hasGuide: false,
  };
}

/** One unit per component folder or loose component file, sorted. */
export function findUnits(componentsDir: string): Unit[] {
  return TIERS.flatMap((tier) => {
    const dir = join(componentsDir, tier);
    return readdirSync(dir)
      .sort()
      .flatMap((entry): Unit[] => {
        const path = join(dir, entry);
        if (statSync(path).isDirectory())
          return SKIP_DIRS.has(entry) ? [] : [folderUnit(tier, entry, path)];
        return isSource(entry) ? [fileUnit(tier, dir, entry)] : [];
      });
  });
}

/** The files a unit's importers may use: top-level sources and `Sub/Sub.tsx`. */
function candidateFiles(unit: Unit) {
  if (!statSync(unit.path).isDirectory()) return [unit.path];
  const override = ENTRY_OVERRIDES[unit.key];
  if (override) return override.map((file) => join(unit.path, file));
  return readdirSync(unit.path)
    .sort()
    .flatMap((entry) => {
      const path = join(unit.path, entry);
      if (!statSync(path).isDirectory()) return isSource(entry) ? [path] : [];
      const own = join(path, `${entry}.tsx`);
      return !SKIP_DIRS.has(entry) && existsSync(own) ? [own] : [];
    });
}

function compilerOptions(root: string): ts.CompilerOptions {
  const { config } = ts.readConfigFile(
    join(root, "tsconfig.json"),
    ts.sys.readFile,
  );
  const { options } = ts.parseJsonConfigFileContent(config, ts.sys, root);
  return { ...options, incremental: false, noEmit: true };
}

const isPascal = (name: string) => /^[A-Z][A-Za-z0-9]*$/.test(name);
const isConstant = (name: string) => /^[A-Z][A-Z0-9_]+$/.test(name);

function isCallable(type: ts.Type) {
  return (
    type.getCallSignatures().length > 0 ||
    type.getConstructSignatures().length > 0
  );
}

function partsOf(
  checker: ts.TypeChecker,
  type: ts.Type,
  node: ts.Node,
): ComponentFacts[] {
  return type
    .getProperties()
    .filter((prop) => isPascal(prop.name))
    .flatMap((prop) => {
      const part = checker.getTypeOfSymbolAtLocation(prop, node);
      if (!isCallable(part)) return [];
      return [
        {
          name: prop.name,
          parts: [],
          axes: axesOf(checker, part, node),
          guideAxes: axesOf(checker, part, node, false),
        },
      ];
    })
    .sort((a, b) => byName(a.name, b.name));
}

/** A React context has only Provider and Consumer; it is not a component. */
function isContext(parts: ComponentFacts[]) {
  const names = parts.map((part) => part.name);
  return names.includes("Provider") && names.includes("Consumer");
}

const byName = (a: string, b: string) =>
  a.localeCompare(b, "en", { numeric: true });

const GENERIC = ts.TypeFlags.TypeParameter | ts.TypeFlags.Conditional;

/** The literal options of a type, or null when a member is not a literal. */
function literalOptions(checker: ts.TypeChecker, type: ts.Type) {
  const resolved =
    type.flags & GENERIC ? checker.getBaseConstraintOfType(type) : type;
  if (!resolved) return null;
  const options: string[] = [];
  for (const member of resolved.isUnion() ? resolved.types : [resolved]) {
    if (member.flags & (ts.TypeFlags.Undefined | ts.TypeFlags.Null)) continue;
    if (!member.isStringLiteral() && !member.isNumberLiteral()) return null;
    options.push(String(member.value));
  }
  return options.length > 0 ? options : null;
}

function propsTypes(checker: ts.TypeChecker, type: ts.Type, node: ts.Node) {
  const signatures = [
    ...type.getCallSignatures(),
    ...type.getConstructSignatures(),
  ];
  return signatures.flatMap((signature) => {
    const [param] = signature.getParameters();
    if (!param) return [];
    const props = checker.getTypeOfSymbolAtLocation(param, node);
    return props.isUnion() ? props.types : [props];
  });
}

/** Each style prop whose type is literals in every props type, or with
 *  `strict` false in any of them. */
function axesOf(
  checker: ts.TypeChecker,
  type: ts.Type,
  node: ts.Node,
  strict = true,
) {
  const props = propsTypes(checker, type, node);
  return STYLE_AXES.flatMap((axis): [string, string[]][] => {
    const options = new Set<string>();
    for (const prop of props) {
      const symbol = prop.getProperty(axis);
      if (!symbol) continue;
      const read = literalOptions(
        checker,
        checker.getNonNullableType(
          checker.getTypeOfSymbolAtLocation(symbol, node),
        ),
      );
      if (!read && strict) return [];
      if (!read) continue;
      read.forEach((option) => options.add(option));
    }
    return options.size > 0 ? [[axis, [...options].sort(byName)]] : [];
  });
}

function exportedValues(checker: ts.TypeChecker, source: ts.SourceFile) {
  const moduleSymbol = checker.getSymbolAtLocation(source);
  const exports = moduleSymbol ? checker.getExportsOfModule(moduleSymbol) : [];
  return exports.flatMap((symbol) => {
    const target =
      symbol.flags & ts.SymbolFlags.Alias
        ? checker.getAliasedSymbol(symbol)
        : symbol;
    if (!(target.flags & ts.SymbolFlags.Value)) return [];
    const type = checker.getTypeOfSymbolAtLocation(target, source);
    return [{ name: symbol.name, type }];
  });
}

function fileFacts(
  checker: ts.TypeChecker,
  source: ts.SourceFile,
  componentsDir: string,
  listValues: boolean,
): FileFacts {
  const components: ComponentFacts[] = [];
  const values: string[] = [];
  for (const { name, type } of exportedValues(checker, source)) {
    const parts = partsOf(checker, type, source);
    const component =
      isPascal(name) &&
      !isConstant(name) &&
      !isContext(parts) &&
      (isCallable(type) || parts.length > 0);
    if (component)
      components.push({
        name,
        parts,
        axes: axesOf(checker, type, source),
        guideAxes: axesOf(checker, type, source, false),
      });
    else if (listValues && !isContext(parts)) values.push(name);
  }
  const path = relative(componentsDir, source.fileName).replace(SOURCE, "");
  return {
    importPath: `@/components/${path}`,
    file: source.fileName,
    components: components.sort((a, b) => byName(a.name, b.name)),
    values: values.sort(),
  };
}

/** The file named after the unit first, then the rest by path. */
function ordered(unit: Unit, files: FileFacts[]) {
  if (unit.key in ENTRY_OVERRIDES) return files;
  const own = (facts: FileFacts) =>
    facts.file === unit.path ||
    facts.file === join(unit.path, `${unit.name}.tsx`);
  return [...files].sort(
    (a, b) =>
      Number(own(b)) - Number(own(a)) || byName(a.importPath, b.importPath),
  );
}

function toneNames(checker: ts.TypeChecker, source: ts.SourceFile) {
  const tones = exportedValues(checker, source).find(
    ({ name }) => name === "tones",
  );
  if (!tones) throw new Error(`${TONES_FILE} no longer exports "tones"`);
  return tones.type
    .getProperties()
    .map((prop) => prop.name)
    .sort();
}

/** The facts of every unit, read with one TypeScript program. */
export function readFacts(frontendRoot: string): CatalogFacts {
  const componentsDir = join(frontendRoot, "src/components");
  const units = findUnits(componentsDir);
  const candidates = new Map(
    units.map((unit) => [unit.key, candidateFiles(unit)]),
  );
  const tonesFile = join(frontendRoot, TONES_FILE);
  const program = ts.createProgram(
    [tonesFile, ...[...candidates.values()].flat()],
    compilerOptions(frontendRoot),
  );
  const checker = program.getTypeChecker();
  const tonesSource = program.getSourceFile(tonesFile);
  if (!tonesSource) throw new Error(`${TONES_FILE} is missing`);
  return {
    tones: toneNames(checker, tonesSource),
    units: units.map((unit) => {
      const override = unit.key in ENTRY_OVERRIDES;
      const files = (candidates.get(unit.key) ?? []).flatMap((file) => {
        const source = program.getSourceFile(file);
        if (!source) throw new Error(`${unit.key}: cannot read ${file}`);
        const facts = fileFacts(checker, source, componentsDir, override);
        return override || facts.components.length > 0 ? [facts] : [];
      });
      return { ...unit, files: ordered(unit, files) };
    }),
  };
}

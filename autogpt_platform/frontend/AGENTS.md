# Frontend

This file provides guidance to coding agents when working with the frontend.

## Essential Commands

```bash
# Install dependencies
pnpm i

# Generate API client from OpenAPI spec
pnpm generate:api

# Start development server
pnpm dev

# Run E2E tests
pnpm test

# Run Storybook for component development
pnpm storybook

# Build production
pnpm build

# Format and lint
pnpm format

# Type checking
pnpm types
```

### Pre-completion Checks (MANDATORY)

After making **any** code changes in the frontend, you MUST run the following commands **in order** before reporting work as done, creating commits, or opening PRs:

1. `pnpm format` — auto-fix formatting issues
2. `pnpm lint` — check for lint errors; fix any that appear. It includes the `design-system/*` rules (see "Taste" below); never raise `scripts/eslint-rules/design-system-baseline.json` to make new code pass
3. `pnpm types` — check for type errors; fix any that appear

Do NOT skip these steps. If any command reports errors, fix them and re-run until clean. Only then may you consider the task complete. If typing keeps failing, stop and ask the user.

4. `pnpm test:unit` — run integration tests; fix any failures

### Code Style

- Fully capitalize acronyms in symbols, e.g. `graphID`, `useBackendAPI`
- Use function declarations (not arrow functions) for components/handlers
- No `dark:` Tailwind classes — the design system handles dark mode (`design-system/no-dark-variant`)
- Use Next.js `<Link>` for internal navigation — never raw `<a>` tags
- No `any` types unless the value genuinely can be anything
- No linter suppressors (`// @ts-ignore`, `// eslint-disable`, `// oxlint-disable`) — fix the actual issue. The only exceptions, each on one line for one rule with the reason after `--`, are a `design-system/*` rule the code cannot meet (see "Taste" below), `no-restricted-syntax` on a domain object's `.key` field (root `AGENTS.md`, "Keyboard handling") and `@next/next/no-img-element` where `next/image` cannot load the image
- **No code nothing uses** — `pnpm knip:check` (CI's `knip` job) fails on an unused file, export or dependency that `knip-baseline.txt` does not list: delete it, add what knip cannot see to `knip.json` or tag the export `/** @public */`, or, when its user lands in a later PR of your stack, run `pnpm knip:baseline` and commit the list
- **React Compiler folders** — the compiler builds the folders in `reactCompilerSources` (`next.config.mjs`: the copilot and the chat organisms `Conversation`, `Message` and `PromptInput`). There the `react-hooks` compiler rules and `exhaustive-deps` are errors (warnings everywhere else), oxlint's `autogpt/no-manual-memo` rejects new `useMemo`/`useCallback`, `"use memo"`/`"use no memo"` and any `memo()` without a `// memo-boundary: <why>` comment above it, and `autogpt/no-hookless-use-function` rejects a `use*` function that calls no hook. `src/reactCompilerCoverage.test.ts` fails on any compiler bailout missing from its `KNOWN_BAILOUTS`. Code written before these rules is grandfathered (`.eslintrc.json` overrides, `scripts/eslint-rules/manual-memo-baseline.json`); those lists can only shrink, and the tests fail when an entry is fixed but not removed
- **File length** — keep files under ~200 lines; extract sub-components or hooks into their own files when a file grows beyond this
- **Function/component length** — keep render functions and hooks under ~50 lines; extract named helpers or sub-components when they grow longer
- **Rate limits are documented** — a PR that adds, removes or changes a sign-in, email or other rate limit updates `docs/platform/rate-limits.md`, and one that changes how the visitor's IP address is found updates `docs/platform/client-ip.md`, in the same PR

### Taste (design system)

**Before you write or change any UI, read @DESIGN.md and follow it.** It is the working guide: which colour role, `Text` variant, `Button` props, radius, shadow, layer and motion token to use for each need, and what to check before you say the work is done. Reuse an existing component before you build a new one: `COMPONENTS.md` lists every shared component with its import path, the options of its style props (`variant`, `size`, `shape`, `tone`, `density`) and when to use it; its other props are in the source. After you add or change one, update its note in `scripts/ds/component-notes.json` and run `npx tsx scripts/ds/component-catalog.ts --write`.

The full rules are in `docs/engineering/design-system.md`; `pnpm lint` enforces them as `design-system/*` rules, and each error names the token or component to use instead.

- **Colour** comes from the role tokens in `src/app/tokens/theme.css` (`bg-surface`, `text-foreground-secondary`, `border-border-base`, `bg-error-surface`, `bg-orange/10`), never shadcn names (`bg-background`, `text-muted-foreground`), raw palette classes (`bg-zinc-200`), hex or `rgb()` values (`bg-[#fff]`); in a string, `rgb(var(--color-<role>))`. Tailwind's palette is reset, so a palette class renders nothing. `design-system/no-shadcn-alias-colours`, `no-raw-palette-classes`, `no-hex-colours` and `no-arbitrary-colour` fail them; artwork, logos, chart series and user-picked palettes go in `ds-colour-exempt.json` with a reason, never a suppression comment. `scripts/ds/palette-map.json` names the role for each palette class.
- **No `dark:` or `light:` classes.** They never render; the tokens carry the theme.
- **A role is used for what it means.** No text role as a fill (use `bg-fill-*`), no `action` as "the dark surface" (use `surface-inverse` with `foreground-inverse`), no `action-foreground` as white on a colour (use `foreground-on-color`).
- **Shape, depth, layers and motion come from tokens too:** a radius step (`rounded-pill` for a control, `rounded-full` only for a true circle), a named shadow step (`shadow-lift`, never `shadow-[…]`), a named layer (`z-overlay`, never `z-50`), and `duration-*`/`ease-*` classes, or `duration`, `ease` and `spring` from `@/components/styles/motion` in Framer Motion.
- **Primitives own their look.** Pick a `variant`, `size` or `tone`; `className` is for layout (on `Text` also truncation, line clamping, wrapping, breaking, `text-balance`/`text-pretty` and alignment). Text goes through the `Text` atom, icons through the `Icon` atom with Hugeicons.
- **No legacy UI:** nothing from `src/components/__legacy__`, `legacy/` paths, `@/components/ui`, `LegacyButton` or `legacy-*` Button variants.
- **No arbitrary values** except layout and transitions; no inline `style` for static values; no classes Tailwind does not generate.
- **No suppressions** unless the code cannot meet a rule; then `// oxlint-disable-next-line design-system/<rule> -- <reason>`, one line, one rule, and never for a colour rule (`ds-colour-exempt.json` holds those).
- **Pixels:** a change to `src/components/**`, `globals.css` or `tailwind*.ts` comes with before/after screenshots at 1440 and 390 px in the PR, or "no pixel change" and how you checked.
- After removing violations, or moving, renaming or splitting a file, run `pnpm lint:ds-baseline` and commit the baseline. Lint fails new violations, counts above the baseline and counts below it (`design-system/baseline-outdated`, until the lower count is committed); only a count equal to the baseline passes.

## Architecture

- **Framework**: Next.js 15 App Router (client-first approach)
- **Data Fetching**: Type-safe generated API hooks via Orval + React Query
- **State Management**: React Query for server state, co-located UI state in components/hooks
- **Component Structure**: Separate render logic (`.tsx`) from business logic (`use*.ts` hooks)
- **Workflow Builder**: Visual graph editor using @xyflow/react
- **UI Components**: shadcn/ui (Radix UI primitives) with Tailwind CSS styling
- **Icons**: Hugeicons (stroke-rounded) only, rendered through the `Icon` atom
- **Feature Flags**: read from the backend's `/api/feature-flags`, which answers from PostHog
- **Error Handling**: ErrorCard for render errors, toast for mutations, Sentry for exceptions
- **Testing**: Vitest + React Testing Library + MSW for integration tests (primary), Playwright for E2E, Storybook for visual

## Environment Configuration

`.env.default` (defaults) → `.env` (user overrides)

## Feature Development

See @CONTRIBUTING.md for complete patterns. Quick reference:

1. **Pages**: Create in `src/app/(platform)/feature-name/page.tsx`
   - Put its logic in a `usePageName.ts` hook; when that grows, split it by concern (e.g. `useSearch`, `useFilters`, `usePagination`), one hook per `.ts` file, never one catch-all hook
   - Put sub-components in local `components/` folder
   - Component props should be `interface Props { ... }` (not exported) unless the interface needs to be used outside the component
2. **Components**: Structure as `ComponentName/ComponentName.tsx` + `useComponentName.ts` + `helpers.ts`
   - Use design system components from `src/components/` (atoms, molecules, organisms)
   - Never use `src/components/__legacy__/*`
3. **Data fetching**: Use generated API hooks from `@/app/api/__generated__/endpoints/`
   - Regenerate with `pnpm generate:api`
   - Pattern: `use{Method}{Version}{OperationName}`
4. **Styling**: Tailwind CSS only, use design tokens, Hugeicons only
   - Import icon data from `@hugeicons/core-free-icons` and render it with the `Icon` atom (`src/components/atoms/Icon/Icon.tsx`), e.g. `<Icon icon={Delete02Icon} size={16} />`.
   - Never render `HugeiconsIcon` directly — the atom applies the 2px design-system stroke width.
   - Type icon-carrying props with `IconSvgElement` from `@hugeicons/react`.
5. **Testing**: Integration tests are the default (~90%). See `TESTING.md` for full details.
   - **New pages/features**: Write integration tests in `__tests__/` next to `page.tsx` using Vitest + RTL + MSW
   - **API mocking**: Use Orval-generated MSW handlers from `@/app/api/__generated__/endpoints/{tag}/{tag}.msw.ts`
   - **Run**: `pnpm test:unit` (integration/unit), `pnpm test` (Playwright E2E)
   - **Storybook**: For design system components in `src/components/`
   - **TDD**: Write a failing test first, implement, then verify
6. **Code conventions**:
   - Use function declarations (not arrow functions) for components/handlers
   - Do not use `useCallback` or `useMemo` unless asked to optimise a given function
   - Do not type hook returns, let Typescript infer as much as possible
   - Never type with `any` unless a variable/attribute can ACTUALLY be of any type
   - avoid index and barrel files

## Writing Tests That Don't Flake

- **Write for a CI runner 2–3× slower than your machine** — drive product timers (an arm delay, a debounce, an auto-dismiss) with fake timers rather than racing them with `sleep`, and wait with `findBy*` or `waitFor`. The shared setup already raises the test timeout to 15 s and Testing Library's to 3 s.
- **Query with `findBy*` after any action that refetches or re-renders, and make a search test's MSW handler answer only the typed query** — `getBy*` reads the list a debounced refetch is about to replace.
- **Assert a callback fired from an effect inside `waitFor`** — `findBy*` resolves on the DOM change, before the effect has run.
- **Match accessible names exactly** (`{ name: "Max" }` or an anchored regex) — the generated MSW mocks fill names from faker, and `/Max/` can match random text in another card. The shared setup seeds faker, so such a collision fails every run rather than now and then.
- **Leave nothing pending when a test file ends** — a timer, a library debounce or a request that lands after teardown fails the shard after every test has passed. The shared setup waits a bounded time for open requests, so settle any request a test holds open on purpose; timers are yours to clear.
- **Playwright: act only on a settled page** — wait for the app's own response, or a state that proves the last action took, before the next step; mark any new first-visit popup as seen in `src/playwright/coverage-fixture.ts`, the way it marks the changelog, and import `test` from there; and read a timeout as a possible backend stall before raising it. A click that lands while a list re-renders, or on a popup covering the control, is lost, and the step then waits out its timeout for a page that never comes.

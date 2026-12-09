import { test as base } from "@playwright/test";
import { markChangelogSeen } from "./utils/changelog";
import { markTopUpPromptSeen } from "./utils/top-up-prompt";
import { addCoverageReport } from "monocart-reporter";

const test = base.extend<{
  autoTestFixture: void;
  changelogSeen: void;
  /** Lets the day's out-of-credits prompt open on its own, for a test that
   * checks when it does. Otherwise it counts as already shown today. */
  topUpPromptOpens: boolean;
  topUpPromptSeen: void;
}>({
  autoTestFixture: [
    async ({ page }, use) => {
      let hasCoverage = false;
      try {
        await page.coverage.startJSCoverage({ resetOnNavigation: false });
        hasCoverage = true;
      } catch {
        // coverage API not available (e.g. non-browser tests)
      }

      await use();

      if (hasCoverage) {
        try {
          const jsCoverageList = await page.coverage.stopJSCoverage();
          if (jsCoverageList.length > 0) {
            await addCoverageReport(jsCoverageList, test.info());
          }
        } catch {
          // Don't let coverage teardown failures mask real test failures
        }
      }
    },
    { scope: "test", auto: true },
  ],
  changelogSeen: [
    async ({ context }, use) => {
      await markChangelogSeen(context);
      await use();
    },
    { scope: "test", auto: true },
  ],
  topUpPromptOpens: [false, { option: true }],
  topUpPromptSeen: [
    async ({ context, topUpPromptOpens }, use) => {
      if (!topUpPromptOpens) await markTopUpPromptSeen(context);
      await use();
    },
    { scope: "test", auto: true },
  ],
});

export { test };
export { expect } from "@playwright/test";

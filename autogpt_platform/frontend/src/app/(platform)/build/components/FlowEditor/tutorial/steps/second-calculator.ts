import { StepOptions } from "shepherd.js";
import {
  waitForNodesCount,
  fitViewToScreen,
  highlightElement,
  removeAllHighlights,
  addSecondCalculatorBlock,
  getSecondCalculatorNode,
} from "../helpers";
import { ICONS } from "../icons";
import { requirementsMet, watchRequirements } from "../requirements";
import { banner } from "../styles";

const getSecondCalculatorFormSelector = (): string | HTMLElement => {
  const secondNode = getSecondCalculatorNode();
  if (secondNode) {
    const selector = `[data-id="form-creator-container-${secondNode.id}-node"]`;
    const element = document.querySelector(selector);
    if (element) {
      return element as HTMLElement;
    }
    return selector;
  }
  const formContainers = document.querySelectorAll(
    '[data-id^="form-creator-container-"]',
  );
  if (formContainers.length >= 2) {
    return formContainers[1] as HTMLElement;
  }
  return '[data-id^="form-creator-container-"]';
};

const getSecondCalcRequirementsHtml = () => `
  <div id="second-calc-requirements-box" class="mt-3 p-3 bg-warning-surface ring-1 ring-warning-border rounded-2xl">
    <p id="second-calc-requirements-title" class="text-body leading-5 font-medium text-warning-foreground m-0 mb-2">⚠️ Required to continue:</p>
    <ul id="second-calc-requirements-list" class="text-body-sm leading-inherit text-warning-foreground m-0 pl-4 space-y-1">
      <li id="req2-b" class="flex items-center gap-2">
        <span class="req-icon">○</span> Enter a number in field <strong>B</strong> (e.g., 2)
      </li>
      <li id="req2-op" class="flex items-center gap-2">
        <span class="req-icon">○</span> Select an <strong>Operation</strong> (e.g., Multiply)
      </li>
    </ul>
    <p class="text-caption leading-inherit text-warning m-0 mt-2 italic">Note: Field A will be connected from the first Calculator's output</p>
  </div>
`;

const REQUIREMENTS = { b: "#req2-b", operation: "#req2-op" };

export const createSecondCalculatorSteps = (tour: any): StepOptions[] => [
  {
    id: "adding-second-calculator",
    title: "Adding Second Calculator",
    text: `
      <div class="text-body text-foreground-emphasis">
        <p class="text-body font-normal text-foreground-emphasis m-0">Great job configuring the first Calculator!</p>
        <p class="text-body font-normal text-foreground-emphasis m-0" style="margin-top: 0.5rem;">Now let's add a <strong>second Calculator block</strong> and connect them together.</p>
        
        <div class="mt-3 p-3 bg-info-surface ring-1 ring-info/30 rounded-2xl">
          <p class="text-body leading-5 font-medium text-info-foreground m-0 mb-1">We'll create a chain:</p>
          <p class="text-body-sm leading-inherit text-info-foreground m-0">Calculator 1 → Calculator 2</p>
          <p class="text-caption leading-inherit text-info m-0 mt-1 italic">The output of the first will feed into the second!</p>
        </div>
      </div>
    `,
    buttons: [
      {
        text: "Back",
        action: () => tour.back(),
        classes: "shepherd-button-secondary",
      },
      {
        text: "Add Second Calculator",
        action: () => tour.next(),
      },
    ],
  },

  {
    id: "second-calculator-added",
    title: "Second Calculator Added! ✅",
    text: `
      <div class="text-body text-foreground-emphasis">
        <p class="text-body font-normal text-foreground-emphasis m-0">I've added a <strong>second Calculator block</strong> to your canvas.</p>
        <p class="text-body font-normal text-foreground-emphasis m-0" style="margin-top: 0.5rem;">Now let's configure it and connect them together.</p>
        
        <div class="mt-3 p-3 bg-success-surface ring-1 ring-success/40 rounded-2xl">
          <p class="text-body leading-5 font-medium text-success m-0">You now have 2 Calculator blocks!</p>
        </div>
      </div>
    `,
    beforeShowPromise: async () => {
      addSecondCalculatorBlock();
      await waitForNodesCount(2, 5000);
      await new Promise((resolve) => setTimeout(resolve, 500));
      fitViewToScreen();
    },
    buttons: [
      {
        text: "Let's configure it",
        action: () => tour.next(),
      },
    ],
  },

  {
    id: "configure-second-calculator",
    title: "Configure Second Calculator",
    text: `
      <div class="text-body text-foreground-emphasis">
        <p class="text-body font-normal text-foreground-emphasis m-0">Now configure the <strong>second Calculator block</strong>.</p>
        ${getSecondCalcRequirementsHtml()}
        ${banner(ICONS.ClickIcon, "Fill in field B and select an Operation", "action")}
      </div>
    `,
    beforeShowPromise: async () => {
      fitViewToScreen();
      await new Promise<void>((resolve) => {
        const checkNode = () => {
          const secondNode = getSecondCalculatorNode();
          if (secondNode) {
            const formContainer = document.querySelector(
              `[data-id="form-creator-container-${secondNode.id}-node"]`,
            );
            if (formContainer) {
              resolve();
            } else {
              setTimeout(checkNode, 100);
            }
          } else {
            setTimeout(checkNode, 100);
          }
        };
        checkNode();
      });
    },
    attachTo: {
      element: getSecondCalculatorFormSelector,
      on: "right",
    },
    when: {
      show: () => {
        const secondNode = getSecondCalculatorNode();
        if (secondNode) {
          highlightElement(`[data-id="custom-node-${secondNode.id}"]`);
        }

        (window as any).__tutorialSecondCalcInterval = watchRequirements(
          getSecondCalculatorNode,
          "second-calc-requirements",
          REQUIREMENTS,
        );
      },
      hide: () => {
        removeAllHighlights();
        if ((window as any).__tutorialSecondCalcInterval) {
          clearInterval((window as any).__tutorialSecondCalcInterval);
          delete (window as any).__tutorialSecondCalcInterval;
        }
      },
    },
    buttons: [
      {
        text: "Back",
        action: () => tour.back(),
        classes: "shepherd-button-secondary",
      },
      {
        text: "Continue",
        action: () => {
          if (requirementsMet(getSecondCalculatorNode(), REQUIREMENTS)) {
            tour.next();
          }
        },
        classes: "shepherd-button-primary",
      },
    ],
  },
];

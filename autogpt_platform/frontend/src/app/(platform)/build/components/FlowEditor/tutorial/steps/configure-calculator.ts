import { StepOptions } from "shepherd.js";
import { TUTORIAL_SELECTORS } from "../constants";
import {
  fitViewToScreen,
  highlightElement,
  removeAllHighlights,
  getFirstNode,
} from "../helpers";
import { ICONS } from "../icons";
import { requirementsMet, watchRequirements } from "../requirements";
import { banner } from "../styles";

const getRequirementsHtml = () => `
  <div id="requirements-box" class="mt-3 p-3 bg-warning-surface ring-1 ring-warning-border rounded-2xl">
    <p id="requirements-title" class="text-body leading-5 font-medium text-warning-foreground m-0 mb-2">⚠️ Required to continue:</p>
    <ul id="requirements-list" class="text-body-sm leading-inherit text-warning-foreground m-0 pl-4 space-y-1">
      <li id="req-a" class="flex items-center gap-2">
        <span class="req-icon">○</span> Enter a number in field <strong>A</strong> (e.g., 10)
      </li>
      <li id="req-b" class="flex items-center gap-2">
        <span class="req-icon">○</span> Enter a number in field <strong>B</strong> (e.g., 5)
      </li>
      <li id="req-op" class="flex items-center gap-2">
        <span class="req-icon">○</span> Select an <strong>Operation</strong> (Add, Multiply, etc.)
      </li>
    </ul>
  </div>
`;

const REQUIREMENTS = { a: "#req-a", b: "#req-b", operation: "#req-op" };

export const createConfigureCalculatorSteps = (tour: any): StepOptions[] => [
  {
    id: "enter-values",
    title: "Enter Values",
    text: `
      <div class="text-body text-foreground-emphasis">
        <p class="text-body font-normal text-foreground-emphasis m-0">Now let's configure the block with actual values.</p>
        ${getRequirementsHtml()}
        ${banner(ICONS.ClickIcon, "Fill in all the required fields above", "action")}
      </div>
    `,
    beforeShowPromise: () => {
      fitViewToScreen();
      return Promise.resolve();
    },
    attachTo: {
      element: TUTORIAL_SELECTORS.CALCULATOR_NODE_FORM_CONTAINER,
      on: "right",
    },
    when: {
      show: () => {
        const node = getFirstNode();
        if (node) {
          highlightElement(`[data-id="custom-node-${node.id}"]`);
        }

        (window as any).__tutorialCheckInterval = watchRequirements(
          getFirstNode,
          "requirements",
          REQUIREMENTS,
        );
      },
      hide: () => {
        removeAllHighlights();
        if ((window as any).__tutorialCheckInterval) {
          clearInterval((window as any).__tutorialCheckInterval);
          delete (window as any).__tutorialCheckInterval;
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
          if (requirementsMet(getFirstNode(), REQUIREMENTS)) {
            tour.next();
          }
        },
        classes: "shepherd-button-primary",
      },
    ],
  },
];

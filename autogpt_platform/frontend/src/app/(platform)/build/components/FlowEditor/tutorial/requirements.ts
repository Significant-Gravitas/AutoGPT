type CalculatorNode = { data?: { hardcodedValues?: Record<string, unknown> } };

// Field name → selector of its line in the step's requirements list.
export type Requirements = Record<string, string>;

export function watchRequirements(
  getNode: () => CalculatorNode | null,
  boxId: string,
  requirements: Requirements,
) {
  let wasComplete = false;

  return setInterval(() => {
    const node = getNode();
    if (!node) return;

    const values = node.data?.hardcodedValues || {};
    let complete = true;
    for (const [field, selector] of Object.entries(requirements)) {
      const filled = isFilled(values[field]);
      complete &&= filled;
      const line = document.querySelector(selector);
      const icon = line?.querySelector(".req-icon");
      if (icon) icon.textContent = filled ? "✓" : "○";
      line?.classList.toggle("text-success", filled);
      line?.classList.toggle("text-warning-foreground", !filled);
    }

    if (complete !== wasComplete) {
      showBoxState(boxId, complete);
      wasComplete = complete;
    }

    const nextBtn = document.querySelector<HTMLElement>(
      ".shepherd-button-primary",
    );
    if (nextBtn) {
      nextBtn.style.opacity = complete ? "1" : "0.5";
      nextBtn.style.pointerEvents = complete ? "auto" : "none";
    }
  }, 300);
}

export function requirementsMet(
  node: CalculatorNode | null,
  requirements: Requirements,
) {
  const values = node?.data?.hardcodedValues || {};
  return Object.keys(requirements).every((field) => isFilled(values[field]));
}

const BOX_STATES = {
  complete: {
    box: ["bg-success-surface", "ring-success/40"],
    title: "text-success",
    text: "🎉 Hurray! All values are completed!",
  },
  incomplete: {
    box: ["bg-warning-surface", "ring-warning-border"],
    title: "text-warning-foreground",
    text: "⚠️ Required to continue:",
  },
};

function showBoxState(boxId: string, complete: boolean) {
  const box = document.querySelector(`#${boxId}-box`);
  const title = document.querySelector(`#${boxId}-title`);
  if (!box || !title) return;

  const [shown, replaced] = complete
    ? [BOX_STATES.complete, BOX_STATES.incomplete]
    : [BOX_STATES.incomplete, BOX_STATES.complete];
  box.classList.remove(...replaced.box);
  box.classList.add(...shown.box);
  title.classList.remove(replaced.title);
  title.classList.add(shown.title);
  title.innerHTML = shown.text;
  document
    .querySelector(`#${boxId}-list`)
    ?.classList.toggle("hidden", complete);
}

function isFilled(value: unknown) {
  return value !== undefined && value !== null && value !== "";
}

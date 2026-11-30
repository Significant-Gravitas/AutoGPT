// Hydrates server HTML with Next's vendored React, the copy the App Router
// runs, and prints the errors React recovered from as JSON once the page has
// committed. The page's <main> has a child that suspends and resolves in the
// next microtask: the way an element of the RSC payload is a lazy node while
// its client component's chunk is still loading, and resolves when the chunk
// arrives. Run it with NODE_ENV set to the build to check (production or
// development). It prints nothing until React commits; whoever runs it bounds
// how long that may take.
import { Window } from "happy-dom";

// React DOM looks for a DOM when it loads, so React comes in after it.
const window = new Window();
for (const name of ["window", "document", "navigator", "Node", "HTMLElement"]) {
  Object.defineProperty(globalThis, name, {
    value: window[name],
    configurable: true,
    writable: true,
  });
}
const { default: React } = await import("next/dist/compiled/react/index.js");
const { hydrateRoot } = await import("next/dist/compiled/react-dom/client.js");
const { renderToString } = await import(
  "next/dist/compiled/react-dom/server.node.js"
);

const h = React.createElement;

function Page({ child, onMain }) {
  return h(
    "div",
    { className: "layout" },
    h(
      "main",
      { ref: onMain },
      h("h1", null, "Title"),
      h("p", null, "Body"),
      child,
    ),
  );
}

// React Flight's lazy node: its init throws the pending chunk, then returns
// the element once the chunk has resolved.
function lazyElement(element) {
  const listeners = [];
  const chunk = {
    status: "pending",
    value: undefined,
    then(resolve) {
      if (chunk.status === "fulfilled") resolve(chunk.value);
      else listeners.push(resolve);
    },
  };
  function arrive() {
    chunk.status = "fulfilled";
    chunk.value = element;
    for (const listener of listeners.splice(0)) listener(element);
  }
  return {
    $$typeof: Symbol.for("react.lazy"),
    _payload: chunk,
    _init(payload) {
      if (payload.status === "fulfilled") return payload.value;
      if (!payload.arriving) {
        payload.arriving = true;
        queueMicrotask(arrive);
      }
      throw payload;
    },
  };
}

const container = window.document.createElement("div");
container.innerHTML = renderToString(
  h(Page, { child: h("section", null, "Rows") }),
);
window.document.body.appendChild(container);

const recovered = [];
let reported = false;
function report() {
  if (reported) return;
  reported = true;
  process.stdout.write(JSON.stringify({ recovered }), () => process.exit(0));
}
// Refs attach in the commit, and React reports what it recovered from before
// the next task.
function onMain(node) {
  if (node) setTimeout(report, 0);
}

// The App Router hydrates in a transition, so the render is concurrent.
React.startTransition(() => {
  hydrateRoot(
    container,
    h(Page, { child: lazyElement(h("section", null, "Rows")), onMain }),
    {
      onRecoverableError(error) {
        recovered.push(String(error.message).split("\n")[0]);
      },
    },
  );
});

import { afterEach, describe, expect, test } from "vitest";
import { openAskFor } from "../jumpTargets";
import { taskView } from "./fixtures";

// Where a jump to a task lands when the task waits on the person: Home's
// "Answer in the chat" and "Open in chat", the chip and the end-of-chat
// line all go to the task, and the chat decides where in it to land.

/** The chat's scroll area holding `html`. */
function chat(html: string) {
  const scroller = document.createElement("div");
  scroller.innerHTML = html;
  document.body.append(scroller);
  return scroller;
}

const CARD = '<article id="task-task-1">Getting started</article>';

function waitingOnAnswer() {
  return taskView({
    title: "Getting started",
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    waiting_on: "Your answer",
    approvals: [],
  });
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("openAskFor", () => {
  test("a task waiting on the person's answer lands on the open question, not on its card", () => {
    const scroller = chat(
      `<div data-chat-ask id="question">Which outcome should I start with?</div>${CARD}`,
    );
    expect(openAskFor(waitingOnAnswer(), scroller)?.id).toBe("question");
  });

  test("of several asks in the chat, the newest is the open one", () => {
    const scroller = chat(
      `<div data-chat-ask id="earlier">Which region?</div>
       <div data-chat-ask id="newest">Which format?</div>${CARD}`,
    );
    expect(openAskFor(waitingOnAnswer(), scroller)?.id).toBe("newest");
  });

  test("a task waiting on an approval lands on its card, which holds the approval", () => {
    const scroller = chat(
      `<div data-chat-ask id="question">Which region?</div>${CARD}`,
    );
    const view = taskView({
      status: "NEEDS_YOU",
      live_status: "NEEDS_YOU",
      waiting_on: "Your OK on 1 action",
      approvals: [
        { review_id: "review-1", tool_call_id: "call-1", waiting: true },
      ],
    });
    expect(openAskFor(view, scroller)).toBeNull();
  });

  test("an app sign-in asked during the reply lands on the app to connect, though the record still says working", () => {
    // The sign-in needs the person at once (live_status) while the stored
    // status stays Working until the keeper runs after the reply.
    const scroller = chat(
      `<div data-chat-ask id="connect">Connect your apps</div>${CARD}`,
    );
    const view = taskView({
      status: "WORKING",
      live_status: "NEEDS_YOU",
      waiting_on: "You to connect Reddit",
      approvals: [],
    });
    expect(openAskFor(view, scroller)?.id).toBe("connect");
  });

  test("a task that waits on nothing lands on its card", () => {
    const scroller = chat(
      `<div data-chat-ask id="question">Which region?</div>${CARD}`,
    );
    expect(openAskFor(taskView({ status: "WORKING" }), scroller)).toBeNull();
    expect(
      openAskFor(
        taskView({ status: "DONE", live_status: "DONE", steps_done: 3 }),
        scroller,
      ),
    ).toBeNull();
  });

  test("with no open ask on the page, the card it is", () => {
    expect(openAskFor(waitingOnAnswer(), chat(CARD))).toBeNull();
    expect(openAskFor(waitingOnAnswer(), null)).toBeNull();
  });
});

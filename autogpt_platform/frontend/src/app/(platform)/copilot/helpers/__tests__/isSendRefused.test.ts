import { ApiError } from "@/lib/api-error";
import { expect, it } from "vitest";
import { SentNowError } from "../../components/SendAtReset/helpers";
import { CopilotAuthError } from "../../helpers";
import { SendInFlightError } from "../../stream/turnRuntime";
import { isSendRefused } from "../isSendRefused";
import { QueueFollowUpFullError } from "../queueFollowUpMessage";
import { ReportedSendError } from "../reportedSendError";
import { SessionStartingError } from "../sessionStartingError";

const LOST = new TypeError("Failed to fetch");

it.each([
  ["no plan", new ApiError("", 402, null), true],
  ["a lost organization", new ApiError("", 403, null), true],
  ["a conflict", new ApiError("", 409, null), true],
  ["a timeout the server answered", new ApiError("", 408, null), false],
  ["a rate limit", new ApiError("", 429, null), false],
  ["a server error", new ApiError("", 500, null), false],
  ["a failed sign-in", new CopilotAuthError(), true],
  ["another send in progress", new SendInFlightError(), true],
  ["a chat still starting", new SessionStartingError(), true],
  ["a full buffer", new QueueFollowUpFullError(), true],
  ["a request lost in transit", LOST, false],
  ["nothing at all", undefined, false],
  ["a send stopped before the chat existed", new ReportedSendError(""), true],
  [
    "a reported refusal",
    new ReportedSendError("", { cause: new ApiError("", 402, null) }),
    true,
  ],
  [
    "a reported loss in transit",
    new ReportedSendError("", { cause: LOST }),
    false,
  ],
  ["a refused send at reset", new SentNowError(new SendInFlightError()), true],
  ["a lost send at reset", new SentNowError(LOST), false],
])(
  "says whether %s means the message was surely not sent",
  (_, error, refused) => {
    expect(isSendRefused(error)).toBe(refused);
  },
);

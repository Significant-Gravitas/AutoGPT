import { z } from "zod";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { INVITATION_DAYS } from "@/services/org-team/invitation-words";
import { theOwner } from "@/components/contextual/PlanContact/message";

import { flagsToRole, getRole, type OrgRole } from "../../../../roleAccess";
import { isExpired, personName, timeLeft } from "../../helpers";

export type AddressKind =
  // These are sent.
  | "new"
  | "again"
  | "replaces"
  // These aren't.
  | "no-seat"
  | "member"
  | "invited"
  | "owner-only"
  | "invalid";

export interface Address {
  email: string;
  kind: AddressKind;
  answer: string;
  isSent: boolean;
  // The expired invitation a new one takes the place of.
  expired?: InvitationResponse;
  // Why nothing is sent, for the result.
  reason?: string;
}

// The button that sends. Going to it from the field doesn't move the address
// into the list, which would move the button from under the pointer.
export const SEND_BUTTON_ID = "send-invitations";

const SEPARATORS = /[\s,;]+/;
const emailSchema = z.string().email();

function isEmail(text: string) {
  return emailSchema.safeParse(text).success;
}

export function splitAddresses(text: string) {
  return text.split(SEPARATORS).filter(Boolean);
}

export function hasSeparator(text: string) {
  return SEPARATORS.test(text);
}

export function isSameAddress(a: string, b: string) {
  return a.toLowerCase() === b.toLowerCase();
}

export function withoutRepeats(emails: string[]) {
  return emails.filter(
    (email, index) =>
      emails.findIndex((other) => isSameAddress(other, email)) === index,
  );
}

interface ReadArgs {
  emails: string[];
  role: OrgRole;
  members: OrgMemberResponse[];
  invitations: InvitationResponse[];
  // Null where seats aren't counted.
  freeSeats: number | null;
  isOwner: boolean;
  ownerName: string | null;
}

// What happens to each address, as the server would answer. Seats go in the
// order the addresses were typed.
export function readAddresses({
  emails,
  role,
  members,
  invitations,
  freeSeats,
  isOwner,
  ownerName,
}: ReadArgs): Address[] {
  let seatsLeft = freeSeats ?? Infinity;

  function takeSeat(address: Address): Address {
    if (seatsLeft <= 0)
      return {
        email: address.email,
        kind: "no-seat",
        answer: "No seat left",
        isSent: false,
        reason: "Not sent. No seat is free.",
      };
    seatsLeft -= 1;
    return address;
  }

  return emails.map((email) => {
    if (!isEmail(email))
      return {
        email,
        kind: "invalid",
        answer: "Not a valid address",
        isSent: false,
        reason: "Not sent. Not a valid address.",
      };

    const member = members.find((row) => isSameAddress(row.email, email));
    if (member)
      return {
        email,
        kind: "member",
        answer: "Already a member",
        isSent: false,
        reason: `Not needed. ${personName(member)} is already a member.`,
      };

    const before = invitations.find((row) => isSameAddress(row.email, email));
    if (!before)
      return takeSeat({
        email,
        kind: "new",
        answer: seatAnswer(freeSeats, seatsLeft),
        isSent: true,
      });

    const roleBefore = flagsToRole(before);
    const givesRole = roleBefore !== "member";
    if (isExpired(before)) {
      if (givesRole && !isOwner)
        return {
          email,
          kind: "owner-only",
          answer: `Only ${theOwner(ownerName)} can invite them again`,
          isSent: false,
          reason: `Not sent. Only ${theOwner(ownerName)} can invite them again.`,
        };
      return takeSeat({
        email,
        kind: "again",
        answer: "Invited before. Sends a new one",
        isSent: true,
        expired: before,
      });
    }

    // The server lets the owner's invitation as a member take the place of one
    // that gives a role. It keeps the seat the other one held.
    if (givesRole && isOwner && role === "member")
      return {
        email,
        kind: "replaces",
        answer: `Invited as ${getRole(roleBefore).withArticle}. This replaces it`,
        isSent: true,
      };
    return {
      email,
      kind: "invited",
      answer: `Invited, ${lowerFirst(timeLeft(before))}`,
      isSent: false,
      reason: `Already invited. ${timeLeft(before)}.`,
    };
  });
}

function seatAnswer(freeSeats: number | null, seatsLeft: number) {
  if (freeSeats === null) return "";
  return seatsLeft === 1 ? "Takes the last seat" : "Takes a seat";
}

function lowerFirst(text: string) {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

function takesSeat({ kind }: Address) {
  return kind === "new" || kind === "again";
}

interface LineArgs {
  addresses: Address[];
  seats: { total: number; free: number } | null;
  role: OrgRole;
}

export interface InviteLine {
  text: string;
  // How many seats short.
  missingSeats: number;
}

// The sentence beside the button: what sending does to the seats.
export function inviteLine({ addresses, seats, role }: LineArgs): InviteLine {
  const sent = addresses.filter((address) => address.isSent);
  const going = sent.filter(takesSeat).length;
  const missingSeats = addresses.filter(
    (address) => address.kind === "no-seat",
  ).length;
  const isNobodyNew =
    addresses.length > 0 &&
    addresses.every(({ kind }) => kind === "member" || kind === "invited");

  if (isNobodyNew)
    return {
      text: "Everyone here is already a member or invited.",
      missingSeats: 0,
    };

  const sentences = [
    // One that only replaces another leaves the seats as they are.
    seats && (sent.length === 0 || going > 0)
      ? seatSentence({ seats, going, missingSeats })
      : "",
    sent.length > 0 && role !== "member"
      ? `They join as ${getRole(role).plural}.`
      : "",
  ];
  return { text: sentences.filter(Boolean).join(" "), missingSeats };
}

interface SeatSentenceArgs {
  seats: { total: number; free: number };
  going: number;
  missingSeats: number;
}

function seatSentence({ seats, going, missingSeats }: SeatSentenceArgs) {
  const { free, total } = seats;
  const isOne = free === 1;
  if (missingSeats > 0) {
    if (free === 0) return "No seat is free.";
    return `Only ${free} ${isOne ? "seat is" : "seats are"} free, so ${going} of your ${going + missingSeats} new people ${going === 1 ? "goes" : "go"} now.`;
  }
  if (going === 0)
    return `${free} of ${total} seats ${isOne ? "is" : "are"} free. An invitation takes one as soon as it's sent.`;
  return isOne
    ? `Holds your last free seat until they join, or for ${INVITATION_DAYS} days.`
    : `Holds ${going} of your ${free} free seats until they join, or for ${INVITATION_DAYS} days.`;
}

export function sendLabel(addresses: Address[]) {
  const count = addresses.filter((address) => address.isSent).length;
  const someWait = addresses.some((address) => address.kind === "no-seat");
  if (count === 0 || (count === 1 && !someWait)) return "Send invitation";
  return `Send ${count} ${count === 1 ? "invitation" : "invitations"}`;
}

import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";

export function soulOf(expert: ExpertSoulUpdate): ExpertSoulUpdate {
  return {
    name: expert.name,
    identity: expert.identity,
    voice_preferences: expert.voice_preferences,
    boundaries: expert.boundaries,
  };
}

export function isSameSoul(one: ExpertSoulUpdate, other: ExpertSoulUpdate) {
  const fields = Object.keys(one) as (keyof ExpertSoulUpdate)[];
  return fields.every((field) => one[field] === other[field]);
}

/** Whether this is what the server has once it was sent: it saves a Soul
 *  without the spaces around its fields. */
export function isSavedAs(sent: ExpertSoulUpdate, saved: ExpertSoulUpdate) {
  const fields = Object.keys(sent) as (keyof ExpertSoulUpdate)[];
  return fields.every((field) => sent[field].trim() === saved[field].trim());
}

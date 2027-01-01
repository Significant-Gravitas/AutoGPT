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

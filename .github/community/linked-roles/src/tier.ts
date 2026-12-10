export interface Tier {
  role_id: string;
  name: string;
  min_opened: number;
  min_merged: number;
}

// The member's tier is the qualifying row with the highest min_merged, then
// the highest min_opened. Null when no row qualifies.
export function pickTier(tiers: readonly Tier[], opened: number, merged: number): Tier | null {
  let best: Tier | null = null;
  for (const tier of tiers) {
    if (opened < tier.min_opened || merged < tier.min_merged) continue;
    if (
      best === null ||
      tier.min_merged > best.min_merged ||
      (tier.min_merged === best.min_merged && tier.min_opened > best.min_opened)
    ) {
      best = tier;
    }
  }
  return best;
}

// A role a member holds beside their tier role, such as Contributor.
export interface ExtraRole {
  role_id: string;
  name: string;
  min_opened: number;
  min_merged: number;
}

// Every extra role the counts earn.
export function earnedExtras(extras: readonly ExtraRole[], opened: number, merged: number): ExtraRole[] {
  return extras.filter((extra) => opened >= extra.min_opened && merged >= extra.min_merged);
}

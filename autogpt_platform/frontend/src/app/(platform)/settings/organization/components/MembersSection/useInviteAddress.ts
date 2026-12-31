import { useEffect } from "react";

import { useAddressParam } from "../../useAddressParam";

interface Args {
  // Null while it isn't known whether this person can invite somebody now.
  canInvite: boolean | null;
  onInvite: () => void;
}

// `?invite=1` opens the invite dialog, for links from other pages. It goes from
// the address at once, so that neither a reload nor Back opens it again.
export function useInviteAddress({ canInvite, onInvite }: Args) {
  const [invite, setInvite] = useAddressParam("invite");
  const isAsked = invite === "1" && canInvite !== null;

  useEffect(
    function openInvite() {
      if (!isAsked) return;
      setInvite(null);
      if (canInvite) onInvite();
    },
    [isAsked, canInvite, setInvite, onInvite],
  );
}

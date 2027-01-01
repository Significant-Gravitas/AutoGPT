"use client";

import { useSearchParams } from "next/navigation";
import { useState } from "react";

// A part of the page's state that the address holds, so a link to another
// value works while the page is open. A change made here shows at once and goes
// into the address, or a link to what the address still said would do nothing.
export function useAddressParam(name: string) {
  const inAddress = useSearchParams().get(name);
  const [shown, setShown] = useState({ inAddress, value: inAddress });
  if (shown.inAddress !== inAddress) setShown({ inAddress, value: inAddress });

  function change(value: string | null) {
    setShown({ inAddress, value });
    const params = new URLSearchParams(window.location.search);
    if (value === null) params.delete(name);
    else params.set(name, value);
    const query = params.toString();
    window.history.replaceState(
      null,
      "",
      query ? `?${query}` : window.location.pathname,
    );
  }

  return [shown.value, change] as const;
}

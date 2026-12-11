import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { computerTitle } from "@/features/computer/helpers";
import { expertKeys, listExperts } from "@/lib/api/experts";
import { OTTO_NAME } from "@/lib/otto";

export function useDesktopCard(expertID: string | null) {
  const [isOpen, setIsOpen] = useState(false);
  const experts = useQuery({
    queryKey: expertKeys.list,
    queryFn: listExperts,
    enabled: expertID !== null,
  });
  const name = expertID
    ? (experts.data?.find((expert) => expert.id === expertID)?.name ?? null)
    : OTTO_NAME;

  function open() {
    setIsOpen(true);
  }

  function close() {
    setIsOpen(false);
  }

  return { title: computerTitle(name), isOpen, open, close };
}

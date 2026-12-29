import { useMountEffect } from "@/lib/useMountEffect";

interface Props {
  onFollow: () => void;
}

/** Mounted once the last waiting card was answered elsewhere, whose answer starts the next turn. */
export function FollowTurn({ onFollow }: Props) {
  useMountEffect(() => {
    onFollow();
  });
  return null;
}

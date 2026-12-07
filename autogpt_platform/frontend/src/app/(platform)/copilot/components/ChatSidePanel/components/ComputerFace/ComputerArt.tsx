"use client";

import Image from "next/image";
import type { ReactNode } from "react";
import { ScreenFace } from "./ScreenFace";
import type { ComputerMood } from "./useComputerFace";

interface Props {
  mood: ComputerMood;
  /** Whose computer it is, shown on its badge. */
  badge: ReactNode;
}

/** The little computer itself, with its face on the screen: a rendered body
 *  with our live screen and badge laid over its own. */
export function ComputerArt({ mood, badge }: Props) {
  return (
    <span aria-hidden className="relative block w-40">
      {/* Multiplied, so the picture's white ground takes the colour of
          whatever the card shows behind it, hover included. */}
      <Image
        src="/_proto-computer/computer.png"
        alt=""
        width={330}
        height={300}
        unoptimized
        className="block h-auto w-full mix-blend-multiply"
      />
      <span className="absolute top-[14%] left-[13.5%] block h-[40%] w-[50.5%] overflow-hidden rounded-sm bg-surface-muted">
        <ScreenFace mood={mood} />
      </span>
      <span className="absolute top-[60.5%] left-[13%] flex size-[14.5%] items-center justify-center overflow-hidden rounded-sm bg-surface">
        {badge}
      </span>
    </span>
  );
}

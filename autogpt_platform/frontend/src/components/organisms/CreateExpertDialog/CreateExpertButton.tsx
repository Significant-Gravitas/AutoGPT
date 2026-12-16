"use client";

import { Button } from "@/components/atoms/Button/Button";
import { useState } from "react";
import { CreateExpertDialog } from "./CreateExpertDialog";

interface Props {
  variant?: "primary" | "secondary";
}

export function CreateExpertButton({ variant = "secondary" }: Props) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <Button variant={variant} size="small" onClick={() => setIsOpen(true)}>
        Create an Expert
      </Button>
      <CreateExpertDialog open={isOpen} onClose={() => setIsOpen(false)} />
    </>
  );
}

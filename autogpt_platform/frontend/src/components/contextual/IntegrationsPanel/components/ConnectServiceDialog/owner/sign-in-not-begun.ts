import { toast } from "@/components/molecules/Toast/use-toast";

/** It isn't known what to ask the service for. */
export class SignInNotBegun extends Error {
  constructor() {
    super("What the sign-in has to ask for couldn't be read");
    this.name = "SignInNotBegun";
  }
}

/** Says so, if that is what `error` is. */
export function saidNotBegun(error: unknown) {
  if (!(error instanceof SignInNotBegun)) return false;
  sayNotBegun();
  return true;
}

export function sayNotBegun() {
  toast({
    title: "We couldn't start the sign-in, so nothing was connected",
    description: "Please try again.",
    variant: "destructive",
  });
}

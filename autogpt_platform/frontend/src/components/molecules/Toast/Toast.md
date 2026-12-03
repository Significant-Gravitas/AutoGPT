# Toast

Use for brief feedback after an action, shown at the bottom of the screen and gone after 5 seconds: a save that worked, a request that failed. Use `Alert` for a notice that must stay on the page, `ErrorCard` for a failed load with retry, and a `Dialog` for anything the person must answer.

The root layout already mounts `Toaster` (`src/app/layout.tsx`). Never mount another one; a second `Toaster` draws every toast again. Do not import `sonner` yourself either: call `toast` from `@/components/molecules/Toast/use-toast`.

## Calling it

- `toast({ title, description, variant })` from anywhere, or `const { toast } = useToast()` in a component. Both are the same function; about 135 files use the hook.
- `variant: "destructive"` is for a failure (about 335 of 400 variant uses). `variant: "success"` (about 45) confirms that an action worked. `variant: "info"` (7) and no variant, a dark neutral toast, cover the rest.
- There is no `warning` or `error` variant: a failure is `destructive`.
- The title is the outcome in a few words ("Workflow saved", "Couldn't delete the schedule"); `description` carries the reason, often the error's `message`.
- `duration` is in milliseconds (5000 by default); `dismissable: false` only stops it from closing on its own: the person can still close it with its close button. `replaceKey` replaces a toast already showing under the same key, so a repeated failure does not stack.
- `useToastOnFail()` returns `toastOnFail(action)`, which builds a `.catch` handler that toasts "Unable to {action}" with the error's message.

## Examples

Correct:

```tsx
const { toast } = useToast();

async function handleDelete() {
  try {
    await deleteSchedule(scheduleId);
    toast({ title: "Schedule deleted", variant: "success" });
  } catch (error) {
    toast({
      title: "Couldn't delete the schedule",
      description: error instanceof Error ? error.message : undefined,
      variant: "destructive",
      replaceKey: "delete-schedule",
    });
  }
}
```

Incorrect: a second Toaster, `sonner` called directly, and a variant that does not exist.

```tsx wrong
import { toast, Toaster } from "sonner";

<Toaster />;
toast({ title: "Couldn't delete the schedule", variant: "error" });
```

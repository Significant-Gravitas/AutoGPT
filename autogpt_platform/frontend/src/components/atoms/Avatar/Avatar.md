# Avatar

Use for a person's or an organisation's picture, with a generated fallback when there is no image. Use `ExpertAvatar` for an expert, `AutopilotAvatar` for Otto and `WorkflowAvatar` for a workflow: each knows its own image source and fallback.

## Parts

- `Avatar` is the round frame, 40px by default. It has no `size` prop: set the size with matching height and width classes on it (`className="h-6 w-6"`). Call sites use `h-5 w-5` (20px) in menus and lists, `h-9 w-9` or the default 40px in rows, larger on profile pages.
- `AvatarImage` takes `src` and `alt`. An empty or missing `src` renders nothing, so you can pass it unconditionally. It uses `next/image` by default; `as="img"` for a URL from a host Next does not allow.
- `AvatarFallback` shows a grey placeholder while an image loads, and a generated marble when there is no image or it fails to load. Pass the person's name as its `children`, a plain string: the name seeds the marble, so the same person gets the same marble everywhere. The string is never shown as text.
- Pass an element as `children` (`<span>AB</span>`) only to draw your own fallback, such as initials, instead of the marble.
- The marble is decorative and hidden from screen readers. When the avatar is the only thing naming the person, pass `accessibleLabel` with their name.
- `AvatarFallback` accepts `size`, but its marble always stretches to fill the frame; size the `Avatar` instead. `square` fills a square frame for a wrapper with smaller corners.

## Examples

Correct:

```tsx
<Avatar className="h-6 w-6">
  <AvatarImage src={user.avatarUrl} alt="" />
  <AvatarFallback>{user.name}</AvatarFallback>
</Avatar>
```

Incorrect: an invented `size` prop on `Avatar`, and the initial passed as a string, which only seeds the marble from one letter, so everyone whose name starts with A shares a marble.

```tsx wrong
<Avatar size="sm">
  <AvatarImage src={user.avatarUrl} alt="" />
  <AvatarFallback>{user.name.charAt(0)}</AvatarFallback>
</Avatar>
```

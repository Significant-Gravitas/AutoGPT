// Gates the Delete action on a team row. Deleting a team removes its
// connections without revoking them at the provider, so it stays hidden until
// that revoke exists; the delete hook, dialog and DELETE route stay in place.
export const SHOW_DELETE_TEAM = false;

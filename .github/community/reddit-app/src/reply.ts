import type { ServerResponse } from "node:http";

// Devvit refuses a nonempty reply that has no Content-Length, and writeHead
// alone makes Node send the body chunked, without one.
export function replyJson(response: ServerResponse, status: number, body: object): void {
  const text = JSON.stringify(body);
  response.writeHead(status, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(text) });
  response.end(text);
}

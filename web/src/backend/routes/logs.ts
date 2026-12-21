// GET /api/logs/stream: the page's log (backend/page-log.ts) for the log bar
// at the foot of the page, as server-sent events. No keepalive, unlike the
// server's: the stream crosses no proxy, only the service worker's relay.
import { pageLog } from "../page-log";
import type { Router } from "../router";
import { eventStream, requestedOffset } from "../sse";

export function logRoutes(router: Router): void {
  router.get("/api/logs/stream", (req) => eventStream(pageLog.follow(requestedOffset(req))));
}

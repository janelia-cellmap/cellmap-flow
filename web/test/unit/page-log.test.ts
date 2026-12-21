// The browser's GET /api/logs/stream (src/backend/page-log.ts), which the log
// bar (static/js/shared/log-panel.js) reads as it reads the Flask dashboard's:
// the lines written before the stream opened, then each new one, numbered,
// and a stream that reconnects is sent only the lines after its Last-Event-ID.
import { expect, it } from "vitest";

import { createBackend } from "../../src/backend";
import { pageLog } from "../../src/backend/page-log";
import type { ApiResponse } from "../../src/contracts";
import { fakeContext, request } from "./backend-fakes";

/** The stream's events, one read at a time (eventStream sends one a chunk). */
function events(res: ApiResponse) {
  if (!("stream" in res)) throw new Error("not a stream");
  expect(res.type).toBe("text/event-stream");
  const reader = res.stream.getReader();
  const decoder = new TextDecoder();
  return { next: async () => decoder.decode((await reader.read()).value) };
}

it("streams the page's log, then each new line, and from where a reconnect left off", async () => {
  const backend = createBackend(fakeContext());
  const at = (second: number) => new Date(2026, 11, 21, 14, 3, second);
  pageLog.write("one", at(5));
  pageLog.write("two", at(6));

  const first = events(await backend.handle(request("GET", "/api/logs/stream")));
  expect(await first.next()).toBe("id: 1\ndata: 14:03:05 one\n\n");
  expect(await first.next()).toBe("id: 2\ndata: 14:03:06 two\n\n");
  const third = first.next();
  pageLog.write("three", at(7));
  expect(await third).toBe("id: 3\ndata: 14:03:07 three\n\n");

  const again = events(await backend.handle(request("GET", "/api/logs/stream", null, { "last-event-id": "2" })));
  expect(await again.next()).toBe("id: 3\ndata: 14:03:07 three\n\n");
});

// The page's log: what main.ts's log (AppContext.log) writes beside the
// browser's console, for the log bar at the foot of the page
// (templates/_log_panel.html, static/js/shared/log-panel.js). GET
// /api/logs/stream (routes/logs.ts) sends it as the Flask dashboard sends its
// own (routes/logging_routes.py), so the bar reads both alike: each line is
// numbered from 1, its number the event's id, and a stream that reconnects
// (Last-Event-ID, or ?offset=) is sent only the lines after it; then each new
// line as it is written. The last MAX_LINES are kept, as the server keeps its
// last 1,000. One log for the page, as the server has one for the dashboard.
import type { SseEvent } from "./sse";

const MAX_LINES = 1000;

export class PageLog {
  private lines: { id: number; text: string }[] = [];
  private written = 0;
  private waiters: (() => void)[] = [];

  /** Add `line`, after the time it was written ("14:03:05"). */
  write(line: string, now = new Date()): void {
    this.lines.push({ id: ++this.written, text: `${now.toTimeString().slice(0, 8)} ${line}` });
    if (this.lines.length > MAX_LINES) this.lines.shift();
    const waiting = this.waiters;
    this.waiters = [];
    for (const wake of waiting) wake();
  }

  /** The lines after number `after` as events, then each new one as it is
   * written. A stream the client dropped is woken by the next line and then
   * returns (eventStream's cancel); until then it holds one pending promise. */
  async *follow(after: number): AsyncGenerator<SseEvent> {
    let sent = after;
    for (;;) {
      const fresh = this.lines.filter((line) => line.id > sent);
      if (!fresh.length) {
        await new Promise<void>((resolve) => this.waiters.push(resolve));
        continue;
      }
      for (const { id, text } of fresh) {
        sent = id;
        yield { id, data: text };
      }
    }
  }
}

/** The page's one log, which main.ts writes. */
export const pageLog = new PageLog();

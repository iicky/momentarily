/**
 * Test entry for live.test.ts: the production Worker (its `scheduled` and
 * `fetch`) plus `HarnessLiveClock`, the production `LiveClock` with test hooks,
 * bundled and run in real workerd through Miniflare.
 *
 * Hooks, all under /harness/ (forwarded to the one live publisher object):
 *   offset?ms=N      the object's clock reads Date.now() + N
 *   alarm            run the alarm handler now, as the runtime would
 *   state            its stored alarm and lease
 *   delete-alarm     drop its alarm
 *   set-alarm?at=T   store an alarm at epoch ms T
 *   ensure           the cron's re-arm request, as the object receives it
 */

import worker, { LiveClock } from '../src/index';
import type { Env } from '../src/index';
import { LIVE_CLOCK_NAME } from '../src/live';

export class HarnessLiveClock extends LiveClock {
  private offsetMs = 0;

  protected override now(): number {
    return Date.now() + this.offsetMs;
  }

  override async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    switch (url.pathname) {
      case '/harness/offset':
        this.offsetMs = Number(url.searchParams.get('ms'));
        return Response.json({ now: this.now() });
      case '/harness/alarm':
        await this.alarm();
        return Response.json({ ran: true });
      case '/harness/state':
        return Response.json({
          now: this.now(),
          alarm: await this.state.storage.getAlarm(),
          lease: (await this.state.storage.get('lease')) ?? null,
        });
      case '/harness/delete-alarm':
        await this.state.storage.deleteAlarm();
        return Response.json({ alarm: null });
      case '/harness/set-alarm': {
        const at = Number(url.searchParams.get('at'));
        await this.state.storage.setAlarm(at);
        return Response.json({ alarm: at });
      }
      case '/harness/ensure':
        return super.fetch(new Request('https://live-clock/ensure', { method: 'POST' }));
      default:
        return super.fetch(request);
    }
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const ns = env.LIVE_CLOCK;
    if (ns !== undefined && url.pathname.startsWith('/harness/')) {
      return ns.get(ns.idFromName(LIVE_CLOCK_NAME)).fetch(request);
    }
    return worker.fetch(request, env);
  },
  scheduled: worker.scheduled,
} satisfies ExportedHandler<Env>;

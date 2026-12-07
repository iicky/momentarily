"use client";

import { Suspense, useMemo } from "react";
import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { useSnapshot, useTopology } from "../../useData";
import { FLOW_CLASS, PageHeader, RouteBullet } from "../../ui";
import { StateMark, clsToMarkKind } from "../../StateMark";
import type { MarkKind } from "../../StateMark";
import { undirected, orderTrip } from "@/lib/stations";
import {
  fmtMinutes,
  fmtRecovery,
  NO_RECOVERY_ESTIMATE,
  fmtRiders,
  platformCrowding,
  serviceLead,
  conditionLabel,
  conditionClass,
  gaugeTone,
  CROWDING_ASSUMPTION,
} from "@/lib/feed";
import type { Snapshot } from "@/lib/types";
import { Gauge } from "../../Gauge";
import { HeadwayRead } from "../../HeadwayRead";
import { headwayFor } from "@/lib/headway";

type Dir = "north" | "south";

// The stop-rail connector between a stop and the next, coloured by the best
// signal we have for that stretch and drawn so precision is legible — a hop we
// actually watched reads apart from one we only know the whole line's condition
// for:
//   1. segment — segment_flow's verdict for this exact hop+direction (solid),
//   3. route   — the line's overall condition, on every stretch we have no
//                closer read for (dotted and dimmed).
// Tier 2 would be the per-direction MOVEMENT call, but the snapshot publishes
// none: by_direction carries alerts only, not a movement regime. There is
// nothing to consult, so the connector falls from the segment verdict straight
// to the line-wide condition. That gap is left explicit here rather than filled
// with a substitute signal. Tier 1 needs the stops in ride order; the route
// tier is order-independent.
type SpineTier = "segment" | "route" | "none";

function spineFor(
  snap: Snapshot,
  route: string,
  dir: Dir,
  fromStop: string,
  ordered: boolean,
): { tier: SpineTier; cls: string } {
  if (ordered) {
    const seg = snap.segment_flow?.segments[`${route}|${dir}|${fromStop}`];
    if (seg) return { tier: "segment", cls: seg.status };
  }
  const r = snap.route_status[route];
  if (r) return { tier: "route", cls: conditionClass(r.condition) };
  return { tier: "none", cls: "" };
}

// Compact three-line key for the rail. Neutral strokes — hue on the rail is the
// state (green normal, amber slowing, grey quiet) — so the key teaches only the
// precision axis: solid watched, dotted line-wide, faint no read.
function SpineLegend() {
  return (
    <div className="spine-legend" aria-hidden>
      <span><i className="conn-key seg" /> Watched — this stretch&apos;s own verdict</span>
      <span><i className="conn-key line" /> Line-wide — the route&apos;s condition, no stretch read</span>
      <span><i className="conn-key none" /> No signal — not judged</span>
    </div>
  );
}

export default function LinePage() {
  return (
    <Suspense fallback={<div className="wrap"><div className="sub">loading…</div></div>}>
      <LineView />
    </Suspense>
  );
}

function LineView() {
  const params = useParams<{ route: string }>();
  const route = decodeURIComponent(params.route);
  const router = useRouter();
  const qp = useSearchParams();
  const { data: snap } = useSnapshot();
  const { data: topo } = useTopology();
  // Direction lives in the URL, so a bookmark, refresh, or the "view on map"
  // link all agree on it.
  const dir: Dir = qp.get("dir") === "south" ? "south" : "north";
  const setDir = (d: Dir) => router.replace(`/lines/${encodeURIComponent(route)}?dir=${d}`);

  // Canonical order from the diagram asset's published patterns (falling back
  // to an adjacency walk) once topology has loaded; otherwise every station
  // that names this line, alphabetized, so the page is still useful before
  // that fetch resolves.
  const { stops, ordered } = useMemo<{ stops: string[]; ordered: boolean }>(() => {
    if (topo) {
      const s = orderTrip(topo.routeStops, topo.edges, route, dir);
      if (s.length) return { stops: s, ordered: true };
    }
    if (!snap) return { stops: [], ordered: false };
    const alpha = Object.values(snap.stations)
      .filter((s) => s.routes_served.includes(route))
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((s) => `${s.gtfs_stop_id}${dir === "north" ? "N" : "S"}`);
    return { stops: alpha, ordered: false };
  }, [topo, snap, route, dir]);

  // One clock for the whole rail. Each row re-derives its crowding estimate
  // against it rather than printing the published figure, which is already a
  // poll old by the time it renders and grows by 20-50 riders a minute at a
  // busy platform.
  const now = Math.floor(Date.now() / 1000);

  return (
    <div className="wrap">
      <PageHeader
        notice
        subtitle={
          <>
            <Link href="/lines">Lines</Link> · {stops.length} stations ·{" "}
            <Link href={`/map/trip?route=${route}&dir=${dir}`}>view on map</Link>
          </>
        }
      />
      <div className="line-head">
        <RouteBullet snap={snap} route={route} size={40} />
        <h2>{route} line</h2>
        <div className="dir-toggle">
          <button className={dir === "north" ? "active" : ""} onClick={() => setDir("north")}>
            Northbound
          </button>
          <button className={dir === "south" ? "active" : ""} onClick={() => setDir("south")}>
            Southbound
          </button>
        </div>
      </div>

      {snap && <RouteVerdict snap={snap} route={route} />}

      {snap && <HeadwayRead obs={headwayFor(snap, route, dir)} />}

      {snap?.platform_crowding && (
        <div className="section-note crowd-note">
          Rider counts are <b>estimates</b>, not measurements: each platform&apos;s
          assumed share of its complex&apos;s usual entry rate for this hour{" "}
          {snap.platform_crowding.method.split_basis ===
          "scheduled_service_over_served_platforms"
            ? "— weighted by how many trains the schedule runs at each platform, or evenly where it doesn't cover them all —"
            : "— split evenly across the platforms in service —"}{" "}
          times how long it has been since a train cleared it. Transfers and exits
          are invisible to it. Full method on any station page.
        </div>
      )}

      {!snap && <div className="sub">loading…</div>}
      {snap && stops.length === 0 && (
        <div className="note">No stations found for this line and direction.</div>
      )}
      {snap && stops.length > 0 && (
        <>
          <SpineLegend />
          <ol className="stoplist">
            {stops.map((stop, i) => (
              <StopRow
                key={stop}
                snap={snap}
                route={route}
                dir={dir}
                stop={stop}
                last={i === stops.length - 1}
                ordered={!!ordered}
                now={now}
              />
            ))}
          </ol>
        </>
      )}
    </div>
  );
}

// The route-level takeaway, above the 59 station rows: the same three facts the
// Status card reads for this line — the published movement condition, how many
// trains are running against this hour's usual, and the recovery estimate when
// it is disrupted — stated once, in one sentence plus compact stats. Silent for
// a line the snapshot carries no status for (the S/SIR shuttle badges).
function routeMarkKind(condition: string): MarkKind {
  if (condition === "disrupted") return "disrupted";
  if (condition === "suspended") return "suspended";
  if (condition === "normal") return "normal";
  return "muted";
}

function RouteVerdict({ snap, route }: { snap: Snapshot; route: string }) {
  const r = snap.route_status[route];
  if (!r) return null;
  const inf = r.recovery;
  const cls = conditionClass(r.condition);
  const supplyTone = gaugeTone(r);
  const recovery =
    inf && (r.condition === "disrupted" || r.condition === "suspended")
      ? inf.recovery_withheld != null
        ? NO_RECOVERY_ESTIMATE
        : inf.recovery_indeterminate
          ? "recovery runs past our forecast"
          : `~${fmtRecovery(inf.recovery_minutes)} to recover`
      : null;
  return (
    <div className={`verdict ${cls}`}>
      <div className="verdict-main">
        <p className="verdict-lead">{serviceLead(r)}</p>
        <div className="verdict-stats">
          <StateMark kind={routeMarkKind(r.condition)} size={16} />
          <span className={`cond ${cls}`}>{conditionLabel(r.condition)}</span>
          {r.service_ratio != null && (
            <span className="verdict-stat">
              <b className={supplyTone}>{(r.service_ratio * 100).toFixed(0)}%</b> of
              usual trains
            </span>
          )}
          {recovery && <span className="verdict-stat">{recovery}</span>}
        </div>
      </div>
      {r.service_percentile != null && (
        <Gauge percentile={r.service_percentile} tone={supplyTone} size={140} />
      )}
    </div>
  );
}

function StopRow({
  snap,
  route,
  dir,
  stop,
  last,
  ordered,
  now,
}: {
  snap: Snapshot;
  route: string;
  dir: Dir;
  stop: string;
  last: boolean;
  ordered: boolean;
  now: number;
}) {
  const id = undirected(stop);
  const meta = snap.stations[id];
  const name = meta?.name ?? id;
  const flow = snap.station_flow?.stations[id] ?? null;
  // Station-flow status still labels the row's badge; the per-stop node dot it
  // used to colour is gone — the movement read now lives on the connectors,
  // tiered by precision, so the rail is no longer a column of grey dots.
  const flowClass = flow ? FLOW_CLASS[flow.status] : null;
  const others = (meta?.routes_served ?? []).filter((r) => r !== route);
  const adaLabel = meta?.ada === 1 ? "ADA" : meta?.ada === 2 ? "ADA partial" : null;
  // Secondary signal, so it rides in front of the flow badge rather than
  // replacing it, and stays muted unless the platform is in the top decile —
  // the badge keeps the only colour on the row. The estimate is for the
  // platform in the direction this page is showing.
  const crowd = platformCrowding(snap.platform_crowding, stop, now);
  // The connector leaving this stop, coloured by the best available signal.
  const spine = spineFor(snap, route, dir, stop, ordered);

  return (
    <li className="stop">
      {!last && (
        <span
          className={`stop-conn ${spine.tier}${spine.cls ? ` ${spine.cls}` : ""}`}
          aria-hidden
        />
      )}
      <Link href={`/stations/${id}`} className="stop-body">
        <span className="stop-name">{name}</span>
        <span className="stop-meta">
          {meta?.borough && <span>{meta.borough}</span>}
          {adaLabel && <span className="ada-badge">{adaLabel}</span>}
          {others.slice(0, 6).map((r) => (
            <RouteBullet key={r} snap={snap} route={r} size={16} />
          ))}
        </span>
      </Link>
      {snap.platform_crowding &&
        (crowd.estimated ? (
          <span className={`stop-crowd ${crowd.band}`} title={CROWDING_ASSUMPTION}>
            {fmtRiders(crowd.riders)} (modelled)
          </span>
        ) : (
          <span className="stop-crowd">no estimate</span>
        ))}
      {flow && flowClass && (
        <>
          <StateMark kind={clsToMarkKind(flowClass)} size={12} />
          <span className={`cond ${flowClass}`}>
            {flow.status}
            {flow.status === "degraded" && flow.worst_recovery
              ? ` · ${
                  flow.worst_recovery.recovery_minutes == null
                    ? NO_RECOVERY_ESTIMATE
                    : `~${fmtRecovery(flow.worst_recovery.recovery_minutes)}`
                }`
              : ""}
          </span>
        </>
      )}
    </li>
  );
}

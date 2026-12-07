"use client";

import { useMemo } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useSnapshot, useCoords, useTopology, useStationFacts, useStationMaintenance } from "../../useData";
import { FLOW_CLASS, PageHeader, RouteBullet } from "../../ui";
import { StateMark, clsToMarkKind } from "../../StateMark";
import { undirected } from "@/lib/stations";
import { Chip } from "../../models/ChartFrame";
import { fmtEta, fmtMinutes, fmtRecovery, fmtRiders, platformCrowding, NO_RECOVERY_ESTIMATE, CROWDING_ASSUMPTION } from "@/lib/feed";
import type { PlatformCrowdingView } from "@/lib/feed";
import type { PlatformCrowding, PlatformCrowdingMethod, SegmentRecovery, SegmentStatus } from "@/lib/types";
import type { StationCoord } from "@/lib/stations";
import type { StationFactsEntry } from "@/lib/facts";
import type { StationMaintenanceEntry } from "@/lib/maintenance";

interface AdjRow {
  route: string;
  direction: string;
  from: string;
  to: string;
  incoming: boolean;
  status: SegmentStatus["status"] | null;
}

export default function StationPage() {
  const params = useParams<{ stopId: string }>();
  const id = undirected(decodeURIComponent(params.stopId));
  const { data: snap } = useSnapshot();
  const { data: coords } = useCoords();
  const { data: topo } = useTopology();
  const { data: facts } = useStationFacts();
  const { data: maintenance } = useStationMaintenance();
  const meta = snap?.stations[id] ?? null;
  const coord: StationCoord | null = coords?.[id] ?? null;
  const flow = snap?.station_flow?.stations[id] ?? null;
  const status = meta?.station_complex_id
    ? snap?.station_status[meta.station_complex_id] ?? null
    : null;
  const fx = facts?.stations[id] ?? null;
  const mx = maintenance?.stations[id] ?? null;

  // Every judged segment touching this station, in either direction.
  const adj = useMemo<AdjRow[]>(() => {
    if (!topo || !snap) return [];
    const rows: AdjRow[] = [];
    for (const e of topo.edges) {
      const out = undirected(e.from) === id;
      const inc = undirected(e.to) === id;
      if (!out && !inc) continue;
      const live = snap.segment_flow?.segments[e.key]?.status ?? null;
      rows.push({
        route: e.route,
        direction: e.direction,
        from: e.from,
        to: e.to,
        incoming: inc && !out,
        status: live,
      });
    }
    return rows.sort((a, b) => a.route.localeCompare(b.route, undefined, { numeric: true }));
  }, [topo, snap, id]);

  const name = meta?.name ?? coord?.name ?? id;

  // Destination labels for the two platforms, falling back to the compass word.
  const northLabel = coord?.north_label ?? "Northbound";
  const southLabel = coord?.south_label ?? "Southbound";

  // Movement through the station, rolled up per direction from the segments
  // touching it: disrupted if any of that direction's segments is, else moving
  // if any was judged at all, else no live read. This is the detail the header
  // chip rolls up — one place for the verdict, one for the per-direction read.
  const movement = useMemo(() => {
    const forDir = (d: "north" | "south") => {
      const segs = adj.filter((a) => a.direction === d);
      if (segs.length === 0) return null;
      return {
        dir: d,
        disrupted: segs.some((s) => s.status === "disrupted"),
        judged: segs.some((s) => s.status !== null),
      };
    };
    const north = forDir("north");
    const south = forDir("south");
    return [north, south].filter((m): m is NonNullable<typeof m> => m != null);
  }, [adj]);

  // A directional stop id to its station name, preferring live metadata, then
  // the coordinate file, and only falling back to the raw id when neither
  // carries the station — so the segment list and worst-segment line read as
  // places, not GTFS ids.
  const nameOf = (dirStop: string): string => {
    const u = undirected(dirStop);
    return snap?.stations[u]?.name ?? coords?.[u]?.name ?? u;
  };

  return (
    <div className="wrap">
      <PageHeader notice subtitle={<Link href="/lines">Lines</Link>} />
      {!snap && <div className="sub">loading…</div>}
      {snap && !meta && !coord && <div className="note">No station with id {id}.</div>}
      {snap && (meta || coord) && (
        <>
          <div className="line-head">
            <h2>{name}</h2>
            {flow && (
              <span className="cond-mark-pair">
                <StateMark kind={clsToMarkKind(FLOW_CLASS[flow.status])} size={14} />
                <span className={`cond ${FLOW_CLASS[flow.status]}`}>{flow.status}</span>
              </span>
            )}
          </div>

          <div className="section-title">Status</div>
          {movement.length > 0 ? (
            <ul className="movelist">
              {movement.map((m) => {
                const compass = m.dir === "north" ? "Northbound" : "Southbound";
                const label = m.dir === "north" ? northLabel : southLabel;
                const cls = m.disrupted ? "disrupted" : m.judged ? "normal" : "unknown";
                const text = m.disrupted ? "disrupted" : m.judged ? "moving" : "no live read";
                return (
                  <li key={m.dir} className="move-row">
                    <span className="move-dir">
                      {compass}
                      {label !== compass && <span className="move-to"> · toward {label}</span>}
                    </span>
                    <StateMark kind={clsToMarkKind(cls)} size={12} />
                    <span className={`cond ${cls}`}>{text}</span>
                  </li>
                );
              })}
            </ul>
          ) : (
            <div className="note muted">No live movement judged through this station right now.</div>
          )}
          {flow && flow.status === "degraded" && (
            <div className="kv-block">
              <div className="kv">
                <span className="k">Worst deficit</span>
                <span className="v">{(flow.worst_deficit * 100).toFixed(0)}%</span>
              </div>
              {flow.worst_segment && (
                <div className="kv">
                  <span className="k">Worst segment</span>
                  <span className="v">
                    {nameOf(flow.worst_segment[0])} → {nameOf(flow.worst_segment[1])}
                  </span>
                </div>
              )}
              {flow.worst_recovery && <RecoveryLine rec={flow.worst_recovery} />}
            </div>
          )}
          {status && (status.elevators_total > 0 || status.escalators_total > 0) && (
            <div className="kv-block">
              {status.elevators_total > 0 && (
                <div className="kv">
                  <span className="k">Elevators out</span>
                  <span className="v">
                    {status.elevators_out}/{status.elevators_total}
                  </span>
                </div>
              )}
              {status.escalators_total > 0 && (
                <div className="kv">
                  <span className="k">Escalators out</span>
                  <span className="v">
                    {status.escalators_out}/{status.escalators_total}
                  </span>
                </div>
              )}
              {status.earliest_elevator_return != null && (
                <div className="kv">
                  <span className="k">Est. return</span>
                  <span className="v">
                    {fmtEta(status.earliest_elevator_return, Math.floor(Date.now() / 1000))}
                  </span>
                </div>
              )}
            </div>
          )}

          <MaintenanceBlock mx={mx} />

          <div className="section-title crowd-title">
            Waiting riders
            <Chip title={CROWDING_ASSUMPTION}>
              modelled estimate
            </Chip>
          </div>
          <WaitingRiders
            pc={snap.platform_crowding}
            stopId={id}
            northLabel={northLabel}
            southLabel={southLabel}
          />

          <div className="section-title">Segments</div>
          {adj.length === 0 ? (
            <div className="note muted">No segments recorded for this station.</div>
          ) : (
            <ul className="seglist">
              {adj.map((a, i) => (
                <li key={`${a.route}${a.direction}${a.from}${i}`}>
                  <RouteBullet snap={snap} route={a.route} size={18} href={`/lines/${a.route}`} />
                  <span className="seg-dir">{a.direction}</span>
                  <span className="seg-path">
                    {a.incoming
                      ? `${nameOf(a.from)} → ${name}`
                      : `${name} → ${nameOf(a.to)}`}
                  </span>
                  {a.status && (
                    <>
                      <StateMark kind={clsToMarkKind(a.status)} size={12} />
                      <span className={`cond ${a.status}`}>{a.status}</span>
                    </>
                  )}
                </li>
              ))}
            </ul>
          )}

          {status && status.alerts.length > 0 && (
            <>
              <div className="section-title">Alerts</div>
              <ul className="alertlist">
                {status.alerts.map((al, i) => (
                  <li key={i}>{al}</li>
                ))}
              </ul>
            </>
          )}

          <StationFactsSection fx={fx} name={name} />
          {/* The reference sheet, demoted below the live answer: identifiers and
              static facts a reader looks up rather than leads with. */}
          <div className="station-facts">
            <div className="station-cols">
              <section>
                <div className="section-title">Station</div>
                <div className="kv">
                  <span className="k">Lines</span>
                  <span className="v station-lines">
                    {(meta?.routes_served ?? coord?.daytime_routes ?? []).map((r) => (
                      <RouteBullet key={r} snap={snap} route={r} size={20} href={`/lines/${r}`} />
                    ))}
                  </span>
                </div>
                {(meta?.borough ?? coord?.borough) && (
                  <div className="kv">
                    <span className="k">Borough</span>
                    <span className="v">{meta?.borough ?? coord?.borough}</span>
                  </div>
                )}
                {coord?.structure && (
                  <div className="kv">
                    <span className="k">Structure</span>
                    <span className="v">{coord.structure}</span>
                  </div>
                )}
                {coord?.line && (
                  <div className="kv">
                    <span className="k">Trunk</span>
                    <span className="v">{coord.line}</span>
                  </div>
                )}
                {coord && (
                  <div className="kv">
                    <span className="k">Location</span>
                    <span className="v">
                      {coord.lat.toFixed(4)}, {coord.lon.toFixed(4)}
                    </span>
                  </div>
                )}
                <div className="kv">
                  <span className="k">GTFS id</span>
                  <span className="v">{id}</span>
                </div>
              </section>

              <section>
                <div className="section-title">Accessibility</div>
                <div className="kv">
                  <span className="k">ADA</span>
                  <span className="v">
                    {meta?.ada === 1
                      ? "Fully accessible"
                      : meta?.ada === 2
                        ? "Partially accessible"
                        : "Not accessible"}
                  </span>
                </div>
                {coord && (
                  <>
                    <div className="kv">
                      <span className="k">Northbound</span>
                      <span className="v">{meta?.ada_northbound ? "step-free" : "—"}</span>
                    </div>
                    <div className="kv">
                      <span className="k">Southbound</span>
                      <span className="v">{meta?.ada_southbound ? "step-free" : "—"}</span>
                    </div>
                  </>
                )}
              </section>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function RecoveryLine({ rec }: { rec: SegmentRecovery }) {
  return (
    <div className="kv">
      <span className="k">Expected recovery</span>
      <span className="v">
        {rec.recovery_withheld != null || rec.recovery_minutes == null
          ? NO_RECOVERY_ESTIMATE
          : rec.recovery_indeterminate
            ? "indeterminate"
            : `~${fmtRecovery(rec.recovery_minutes)} (${fmtRecovery(rec.recovery_minutes_low)}–${fmtRecovery(rec.recovery_minutes_high)})`}
      </span>
    </div>
  );
}

// Maintenance history for the stop, read from the committed
// station_maintenance.json sidecar and shown directly beneath the live E&E
// status: what the live block reports right now, this reports over time. Counts
// are this month, closures this year, both reduced from our own archives (the
// hourly E&E feed and the parsed planned-work windows). Rendered only when the
// stop has something to report, so a station with no equipment and no announced
// work shows nothing rather than a row of zeros.
function MaintenanceBlock({ mx }: { mx: StationMaintenanceEntry | null }) {
  if (
    !mx ||
    (mx.elevator_outages === 0 && mx.escalator_outages === 0 && mx.planned_closures === 0)
  ) {
    return null;
  }
  return (
    <>
      <div className="section-title crowd-title">
        Maintenance
        <Chip title="From our own hourly elevator/escalator archive and planned-work advisories. Outage counts cover this month; closures cover this year.">
          history
        </Chip>
      </div>
      <div className="kv-block">
        {mx.elevator_outages > 0 && (
          <div className="kv">
            <span className="k">Elevator outages, this month</span>
            <span className="v">{mx.elevator_outages}</span>
          </div>
        )}
        {mx.escalator_outages > 0 && (
          <div className="kv">
            <span className="k">Escalator outages, this month</span>
            <span className="v">{mx.escalator_outages}</span>
          </div>
        )}
        {mx.median_repair_hours != null && (
          <div className="kv">
            <span className="k">Median time to repair</span>
            <span className="v">
              {fmtRepair(mx.median_repair_hours)}
              <span className="muted"> · over {mx.resolved_outages} repaired</span>
            </span>
          </div>
        )}
        {mx.planned_closures > 0 && (
          <div className="kv">
            <span className="k">Planned closures, this year</span>
            <span className="v">{mx.planned_closures}</span>
          </div>
        )}
      </div>
    </>
  );
}

// A median repair span in the unit that reads cleanly: minutes under an hour,
// hours up to a couple of days, days beyond that.
function fmtRepair(hours: number): string {
  if (hours < 1) return `${Math.round(hours * 60)} min`;
  if (hours < 48) return `${hours.toFixed(1)} h`;
  return `${(hours / 24).toFixed(1)} d`;
}

// Estimated riders waiting on this station's two platforms.
//
// The whole point of the section is that this is modelled, not counted, so the
// assumption it rests on is on the page in plain English rather than behind a
// hover: the ridership feed counts fare swipes per COMPLEX, nothing says which
// platform a rider walked to, and the even split across served platforms is
// therefore ours, not the MTA's. A platform we cannot estimate says so and says
// why — it never renders as an empty platform.
function WaitingRiders({
  pc,
  stopId,
  northLabel,
  southLabel,
}: {
  pc: PlatformCrowding | null;
  stopId: string;
  northLabel: string;
  southLabel: string;
}) {
  if (!pc)
    return (
      <div className="note muted">
        No crowding estimate in this snapshot — the surface is absent for every
        platform, not just this station. It appears once the feed carries both a
        ridership baseline and recent train movement.
      </div>
    );
  const now = Math.floor(Date.now() / 1000);
  const abstained = Object.values(pc.abstained).reduce((a, b) => a + b, 0);
  return (
    <>
      <div className="section-note crowd-note">
        Riders who have entered this complex since a train last cleared the
        platform. Nobody counts people on platforms: this is the complex&apos;s usual
        entry rate for this hour,{" "}
        {pc.method.split_basis === "scheduled_service_over_served_platforms" ? (
          <b>
            split across the platforms in service in proportion to how many trains
            the schedule runs at each (or evenly, at a complex the schedule
            doesn&apos;t fully cover this hour)
          </b>
        ) : (
          <b>split evenly across the platforms in service</b>
        )}{" "}
        — an assumption of ours, because the ridership feed counts fare swipes per
        complex and no feed says which platform a rider walked to. It also cannot
        see {pc.method.excludes.join(" or ")}: anyone transferring in for free, and
        everyone who just stepped off an arriving train, are missing from it.
      </div>
      <div className="kv-block">
        <WaitingRow label={northLabel} view={platformCrowding(pc, `${stopId}N`, now)} method={pc.method} />
        <WaitingRow label={southLabel} view={platformCrowding(pc, `${stopId}S`, now)} method={pc.method} />
      </div>
      <div className="chart-meta">
        <Chip>unit: riders</Chip>
        <Chip tone="muted" title="Recomputed on this page against your clock; the published figure is only true as of the snapshot.">
          {pc.method.formula}
        </Chip>
        <Chip tone="muted">split: {pc.method.split_basis.replace(/_/g, " ")}</Chip>
        <Chip tone="muted">excludes: {pc.method.excludes.join(", ")}</Chip>
        <Chip tone="muted">
          cap: {pc.method.max_gap_minutes}m gap · {pc.method.served_window_minutes}m service window
        </Chip>
        <Chip tone="muted" title={`${pc.method.baseline_window_start} → ${pc.method.baseline_window_end}`}>
          baseline {pc.method.baseline_window_start.slice(0, 10)} →{" "}
          {pc.method.baseline_window_end.slice(0, 10)}
        </Chip>
        <Chip tone="muted">{pc.n_platforms.toLocaleString()} platforms estimated</Chip>
        {abstained > 0 && <Chip tone="muted">{abstained.toLocaleString()} abstained</Chip>}
      </div>
    </>
  );
}

function WaitingRow({
  label,
  view,
  method,
}: {
  label: string;
  view: PlatformCrowdingView;
  method: PlatformCrowdingMethod;
}) {
  // The band is emphasis, so say in words what the emphasis means. Only the top
  // decile and percentile earn a chip; below that the number speaks for itself.
  const rank =
    view.estimated && view.band === "extreme"
      ? "busier than 99% of platforms"
      : view.estimated && view.band === "heavy"
        ? "busier than 90% of platforms"
        : null;
  return (
    <div className="crowd-row">
      <div className="crowd-head">
        <span className="crowd-dir">{label}</span>
        {rank && <Chip title="Against the measured spread of this estimate across the system: p50 = 28 riders, p90 = 86, p99 = 270.">{rank}</Chip>}
        {view.estimated ? (
          <span className={`crowd-count ${view.band}`} title={CROWDING_ASSUMPTION}>
            {fmtRiders(view.riders)} (modelled)
          </span>
        ) : (
          <span className="crowd-count none">no estimate</span>
        )}
      </div>
      <div className="crowd-inputs">
        {view.estimated
          ? `${Math.round(view.minutesSince)} min since a train cleared · assumed share of usual entries ${view.entriesPerMin.toFixed(1)}/min`
          : view.reason === "gap_exceeds_cap"
            ? `last train ${Math.round(view.minutesSince ?? 0)} min ago, past the ${method.max_gap_minutes}-minute cap — beyond it the count stops describing a crowd`
            : `no ridership baseline for this complex, or no train seen on this platform in the last ${method.served_window_minutes} min`}
      </div>
    </div>
  );
}

// Reference facts about the stop, below the live-status content: a Commons
// photo, the year it opened, a landmark designation, public-art credits, and
// where it ranks by annual ridership. All build-time joined (station_facts.json)
// and carried as a static asset — nothing here is fetched live per request.
function StationFactsSection({ fx, name }: { fx: StationFactsEntry | null; name: string }) {
  if (!fx) return null;
  const hasArt = (fx.art?.length ?? 0) > 0;
  const hasLandmark = (fx.heritage?.length ?? 0) > 0;
  const hasKv = fx.opened_year != null || hasLandmark || fx.ridership != null;
  if (!fx.photo && !hasKv && !hasArt) return null;

  const photo = fx.photo;
  const m = fx.match;
  return (
    <>
      <div className="section-title">Station facts</div>

      {photo && (
        <figure className="facts-photo">
          {/* eslint-disable-next-line @next/next/no-img-element -- Commons photo,
              no build-time dimensions; next/image would need remote host config. */}
          <img
            src={photo.thumb_url ?? photo.image_url}
            alt={photo.title || `${name} station`}
            loading="lazy"
          />
          <figcaption>
            <a href={photo.source} target="_blank" rel="noopener noreferrer">
              {photo.artist ? `Photo: ${photo.artist}` : "Photo via Wikimedia Commons"}
            </a>
            {photo.license && (
              <>
                {" · "}
                {photo.license_url ? (
                  <a href={photo.license_url} target="_blank" rel="noopener noreferrer">
                    {photo.license}
                  </a>
                ) : (
                  photo.license
                )}
              </>
            )}
          </figcaption>
        </figure>
      )}

      {hasKv && (
        <div className="kv-block">
          {fx.opened_year != null && (
            <div className="kv">
              <span className="k">Opened</span>
              <span className="v">{fx.opened_year}</span>
            </div>
          )}
          {hasLandmark && (
            <div className="kv">
              <span className="k">Landmark</span>
              <span className="v">
                <span className="landmark-badge" title={fx.heritage?.join("; ")}>
                  ★ designated
                </span>
              </span>
            </div>
          )}
          {fx.ridership && (
            <div className="kv">
              <span className="k">Ridership</span>
              <span className="v">
                #{fx.ridership.rank} of {fx.ridership.of}
                <span className="facts-sub">
                  {" "}
                  · {fx.ridership.annual_entries.toLocaleString("en-US")} entries/yr
                </span>
              </span>
            </div>
          )}
        </div>
      )}

      {hasArt && (
        <>
          <div className="section-title facts-art-title">Public art</div>
          <ul className="artlist">
            {fx.art?.map((a, i) => (
              <li key={`${a.title ?? ""}${i}`}>
                <span className="art-title">
                  {a.link ? (
                    <a href={a.link} target="_blank" rel="noopener noreferrer">
                      {a.title ?? "Untitled"}
                    </a>
                  ) : (
                    (a.title ?? "Untitled")
                  )}
                </span>
                <span className="art-meta">
                  {[a.artist, a.year, a.material].filter(Boolean).join(" · ")}
                </span>
              </li>
            ))}
          </ul>
        </>
      )}

      {m && (
        <div className="facts-src">
          {fx.wikidata_qid && (
            <a
              href={`https://www.wikidata.org/wiki/${fx.wikidata_qid}`}
              target="_blank"
              rel="noopener noreferrer"
            >
              Wikidata
            </a>
          )}
          {" · matched by "}
          {m.authoritative ? "Onestop ID" : m.method === "coordinate" ? "coordinates" : "Onestop location"}
          {!m.authoritative && " (approx.)"}
        </div>
      )}
    </>
  );
}

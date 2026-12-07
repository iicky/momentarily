/**
 * The data notice every published v1 object carries in its `disclaimer` field,
 * and the site shows beside its data, as the MTA data feed terms require: say
 * the data was obtained from MTA servers and is redistributed from ours, say it
 * may not be real time (every feed can lag the MTA's live data by more than a
 * minute), and never state or imply it is accurate, complete or timely.
 *
 * Defined once for the Worker and the site. The Python mirror is DISCLAIMER in
 * src/momentarily/schema.py, which the committed schemas carry as the field's
 * default; worker/test/notice.test.ts pins this text against them.
 */
export const DISCLAIMER =
  "Momentarily obtains this data from MTA servers and redistributes it from " +
  "its own servers. It may not be real time: it can lag the MTA's live data " +
  "by more than a minute. It is not guaranteed to be accurate, complete or " +
  "timely. Momentarily is not affiliated with or endorsed by the MTA.";

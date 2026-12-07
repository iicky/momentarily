/**
 * Cross-language parity for the MTA-terms data notice. The Worker and the site
 * read DISCLAIMER from shared/notice.ts; the Python side defines its own copy
 * (momentarily.schema.DISCLAIMER), which every committed schema carries as the
 * `disclaimer` field's default (tests/test_parity.py keeps those schemas in
 * step with Pydantic). Route shapes are published by the Python trainer, so
 * this is the only check that its notice matches the Worker's word for word.
 */

import { describe, expect, test } from 'vitest';

import { DISCLAIMER } from '../../shared/notice';
import entrancesSchema from '../../schema/entrances.schema.json';
import routeShapesSchema from '../../schema/route_shapes.schema.json';
import snapshotSchema from '../../schema/snapshot.schema.json';

describe('the data notice is the same text in TypeScript and Python', () => {
  test.each([
    ['snapshot', snapshotSchema],
    ['entrances', entrancesSchema],
    ['route_shapes', routeShapesSchema],
  ])('%s schema default matches shared/notice.ts', (_name, schema) => {
    expect(schema.properties.disclaimer.default).toBe(DISCLAIMER);
  });
});

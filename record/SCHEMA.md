# Case record schema

This is the schema of the `record/` module: it holds the tilt, the street direction and the crop data of a building. The
run does not call `record/` today (see "Wiring limits" in `docs/DATA_AND_WEIGHTS.md`). What a run writes is in the README, under
"What a run writes", and it includes `run_record.json`.

One JSON file per run per building: `<data_dir>/records/<building_id>/<run_id>.json`. A rerun is a new file.
Top level: `schema_version` (`config.RECORD_SCHEMA_VERSION`), `building_id`, `run_id`, `building`, `panoramas`, `crops`.
A field is written once per run (once per key for keyed levels) and only by its owner module. Later modules add
fields by bumping `RECORD_SCHEMA_VERSION`. A value that is not strict JSON (NaN, infinity) is refused. `load` refuses
a file whose `building_id` and `run_id` do not match its location. Names (building id, run id, keys) are whole
strings of letters, digits, dot, underscore and hyphen, may not end in a dot, and may not be Windows device names.

## Fields written today

| Field path | Level / key | Owner | Unit | Source |
|---|---|---|---|---|
| `building.street_bearing_deg` | building | 1b | deg, [0, 180), clockwise from true north | `DirectionResult.bearing_deg` (`geometry/street_direction.py`) |
| `building.street_verdict` | building | 1b | none | `DirectionResult.verdict` |
| `building.facade_normal_deg` | building | 1b | deg, clockwise from true north | `street_direction.facade_normals`, passed by the caller |
| `panorama.tilt.pitch_offset_deg` | panorama key | 0 | deg | tilt estimate, heading aligned level frame |
| `panorama.tilt.roll_deg` | panorama key | 0 | deg | tilt estimate |
| `panorama.tilt.sigma_pitch_offset_deg` | panorama key | 0 | deg | tilt estimate (bootstrap standard error) |
| `panorama.tilt.sigma_roll_deg` | panorama key | 0 | deg | tilt estimate |
| `panorama.tilt.verdict` | panorama key | 0 | none | `MEASURED` or `NOT_MEASURABLE` |
| `panorama.tilt.systematic_floor_deg` | panorama key | 0 | deg | `config.TILT_SYSTEMATIC_FLOOR_DEG` |
| `panorama.tilt.heading_deg` | panorama key | 0 | deg, clockwise from true north | heading the tilt is defined for (`TiltEstimate.heading_deg`); the tilt is valid for this heading only |
| `panorama.tilt.n_inliers` | panorama key | 0 | none | vertical segments kept by the robust fit (`TiltEstimate.n_inliers`) |
| `panorama.tilt.rule_pv2b_holds` | panorama key | 0 | none, true/false/null | rule P-V2b (`TiltEstimate.rule_pv2b_holds`); null with fewer than two usable crops |
| `crop.pano_date` | frame key | 1a | none | sidecar `pano_date` (`acquisition/streetview.py` `_sidecar_base`) |
| `crop.heading_deg` | frame key | 1a | deg | sidecar `heading_deg` |
| `crop.pitch_deg` | frame key | 1a | deg, positive up | sidecar `pitch_deg` |
| `crop.fov_deg` | frame key | 1a | deg | sidecar `fov_deg` |
| `crop.size` | frame key | 1a | px, "WxH" | sidecar `size` |
| `crop.heading_reference` | frame key | 1a | none | sidecar `heading_reference` |
| `crop.file_sha256` | frame key | 1a | none | SHA-256 of the image file |

Module 2 (segmentation) writes no field yet.

## Empty slots (names only, no fields yet)

Modules 3, 4, 5, 6, 7, 8, 9, 10, 11, 12.

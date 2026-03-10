# JSON Dataset Schema

Use this when `pynwb` is not installed or when you want a lightweight local interchange format.

## Top-level fields

- `cell_id`: string
- `source`: string
- `metadata`: object
- `sweeps`: array of sweep objects

## Sweep object

- `protocol_id`: string
- `dt_ms`: number
- `current_units`: string, typically `uA_per_cm2`
- `current`: array of numbers
- `voltage_mV`: array of numbers
- `holdout`: boolean
- `tags`: array of strings such as `hyperpolarizing`, `depolarizing`, `ramp`, `noise`
- `recording_site`: string
- `protocol_metadata`: optional object
- `recording_metadata`: optional object

## Notes

- `current` and `voltage_mV` must have the same length.
- Include at least one held-out sweep if you want meaningful generalization scoring.
- Include hyperpolarizing, depolarizing, ramp, and noisy protocols when possible; the pipeline scores protocol adequacy explicitly.

# Independent boundary acceptance case map

Test artifact SHA-256 is `a9125b4f1eb999dfcaaa289091936379d575fb4458e5416c8303a8d71218a23f`.
The source was already partially repaired when this lane started. The saved RED is not a clean a787 baseline.

| Required boundary | Independent test | Current result | Plan gate |
|---|---|---:|---|
| Public `SetCalculator.set_calculator`, one owned-sink failure, original construction error represented, no fallback | `test_public_set_calculator_sink_failure_is_once_and_preserves_exception` | PASS | Gate 1 |
| Legacy per-line second-write failure preserves the first write and propagates | `test_legacy_log_info_second_write_failure_keeps_first_line_and_propagates` | RED | Gate 1 |
| Adapter configuration drift is global before child build/forward, N not-attempted | `test_adapter_configuration_drift_rejects_all_frames_before_build_or_forward` | PASS | Gates 2, 3 |
| Missing input with a foreign legacy output backs it up and publishes a new banner/error | `test_missing_input_preserves_foreign_output_and_publishes_legacy_error` | RED | Public parser boundary |
| Malformed legacy `#sp(verbose=2)` has old banner/error and no parsing/task transcript | `test_malformed_legacy_sp_emits_banner_and_error_without_parse_transcript` | PASS | Public parser boundary |
| Frozen old body payload and real returned SHA equal the canonical helper | `test_canonical_fingerprint_matches_frozen_payload_and_real_sha` | PASS 3 variants | Gate 2 |
| Synthetic four-frame execution has four forwards, API success, three receipts with eight keys, artifact-v3 without terminal flags | `test_green_outcome_has_three_v3_receipts_and_disk_has_no_terminal_flags` | PASS | Gates 3, 5 |
| Independent log close plus later status cleanup failures retain frame receipt, order issues, and consume owned descriptors | `test_persistence_failure_retains_receipt_orders_issues_and_closes_once` | PASS | Gate 4 |
| Independent log and status write failures retain every prior verified receipt and consume all descriptors | `test_log_and_status_write_faults_retain_all_prior_verified_receipts` | PASS 2 variants | Gate 4 |
| Invalid JSON readback becomes typed parse failure and all owned descriptors close once | `test_invalid_json_readback_is_typed_and_closes_all_descriptors_once` | PASS | Gate 4 |
| Public CLI exit 0 vs nonzero follows fake backend process outcome; failure disk record has no terminal flags | `test_public_cli_uses_process_outcome_not_disk_flags` | PASS 2 variants | Gates 4, 5 |

## Explicit limitations

- This artifact does not independently prove the exact seed 1, preflight 0, evaluation 4, total 5 calculator and PES constructor counts or maximum live PES 1. The green four-frame case proves four synthetic forwards and calculator restoration through the reused registered-authority scaffold, but it does not impersonate a real PES. The existing registered-factory unit scaffold covers zero preflight child builds and four evaluation child builds. This lane does not relabel that as independent end-to-end construction proof.
- The public CLI cases use a fake backend only. They prove CLI exit authority and disk-schema behavior, not model qualification.
- Missing and unreadable inputs are represented by the missing-path case. A separate permission-denied case is not reliable when executed as a privileged local user.
- The requested `production-review-code-r2`, `review-boundary-probes-r1.log`, and `adapter-drift-preflight-probe-r2.log` names were not present under the repository artifact root. The available primary review was `collection-code-review-r1.json`, and the external review evidence used was `production-review-code/review-probes-r3.log`.
- No real model, pretrained load, GPU, QM, dependency change, deletion, observer edit, comparator edit, or production edit occurred in this lane.

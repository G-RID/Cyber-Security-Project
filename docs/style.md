# Brief writing style

These rules apply to every phrase, playbook step and report sentence that Brief writes.
The reader is a security analyst who is busy and may be new to the field.

## Rules

1. **Short sentences.** Aim for 20 words or fewer. One idea per sentence.
2. **Second person.** Talk to the analyst: "Block the address", "You should see no new connections".
3. **No jargon to look up.** Say "connection attempts", not "SYN flags". Say "replies", not "backward packets". If a technical word is needed, explain it once.
4. **Plain verdicts.** Use the name from `verdict_phrase`, such as "a scan for open ports", not `PORT_SCAN`.
5. **Feature phrases are fragments.** Each one finishes the sentence "The model noticed ...". Write it as a noun phrase with no full stop.
6. **Say what, not how sure.** Confidence lives in its own section. Do not hedge inside a phrase.
7. **Defensive only.** Steps are about blocking, limiting, checking and recording. Never describe how to attack.
8. **Fixed placeholders.** Use only `{src_ip}`, `{dst_ip}`, `{dst_port}`, `{start}`, `{end}`, `{flow_count}`, `{severity}`.
9. **Deterministic.** No dates from the clock, no random wording. The same incident gives the same text.

## Three examples

| Instead of | Write |
| --- | --- |
| `syn_count` is elevated | The model noticed an unusually high number of connection attempts. |
| `PORT_SCAN` confirmed, margin 0.31 | This looks like a scan for open ports. |
| Implement egress filtering for `{dst_ip}` | Block outgoing traffic from `{src_ip}` to `{dst_ip}` right away. |

## Adding a feature

Add the feature to `CANONICAL_FEATURES`, then add a `"high"` and a `"low"` phrase in
`backend/brief/phrases.py`. The coverage test in `tests/test_brief_phrases.py` fails until you do.

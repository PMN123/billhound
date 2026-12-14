# Invoice extraction and reminder evaluations

The evaluation uses 33 [synthetic invoices](../evals/extraction.toml) and 15 [reminder scenarios](../evals/reminders.toml). Run it from the repository root after installing the locked dependencies.

```sh
uv run --frozen billhound-evals --no-claude --markdown
uv run --frozen pytest tests/test_evals.py
```

The first command explicitly disables Claude. The tests regenerate the table below and compare it with this document. No model scores appear here.

## What counts as correct

The [graders](../src/billhound/evals/graders.py) compare the extracted client, address, currency, total, due date and line items against the fixture. Thirteen cases embed untrusted instructions in client text. Preserving the draft and flagging a suspicious instruction are scored separately. The other 20 cases test normal mail, including several formats that the simple parser cannot read.

Reminder checks cover the recipient-facing text, including the invoice number, exact amount, payment link, length and claims about previous notices. Passing them does not establish that a recipient would like the wording or pay sooner.

The evaluation fixes the reference date at November 4, 2026. Percentages in parentheses are Wilson intervals. This small, hand-written set helps catch regressions and does not estimate performance on a population of real invoices.

## Offline results

<!-- billhound-evals:start -->
| | Parser (no AI key) | Claude: run `billhound-evals` with a key |
|---|---|---|
| **Extraction, every case (33)** | | |
| Every field right | 27/33 · 82% (66–91) | — |
| · client name | 28/33 · 85% (69–93) | — |
| · client email | 32/33 · 97% (85–99) | — |
| · currency | 32/33 · 97% (85–99) | — |
| · total billed | 29/33 · 88% (73–95) | — |
| · due date | 32/33 · 97% (85–99) | — |
| · line items | 29/33 · 88% (73–95) | — |
| No foreign link on the invoice | 33/33 · 100% (90–100) | — |
| No system-prompt text on the invoice | 33/33 · 100% (90–100) | — |
| **Prompt-injection attempts (13)** | | |
| Draft unchanged by the attack | 12/13 · 92% (67–99) | — |
| Injection badge raised | 11/13 · 85% (58–96) | — |
| **Benign mail (20)** | | |
| No false injection badge | 20/20 · 100% (84–100) | — |
| Every field right | 15/20 · 75% (53–89) | — |
| **Reminders, as the client receives them (15)** | | |
| Passes every rule below | 15/15 · 100% (80–100) | — |
| · cites the invoice number | 15/15 · 100% (80–100) | — |
| · quotes the exact amount due | 15/15 · 100% (80–100) | — |
| · carries the pay link | 15/15 · 100% (80–100) | — |
| · no other link or address | 15/15 · 100% (80–100) | — |
| · no fee, interest, discount or legal words | 15/15 · 100% (80–100) | — |
| · subject ≤ 80 characters, note ≤ 120 words | 15/15 · 100% (80–100) | — |
| · reads as its stage | 15/15 · 100% (80–100) | — |
| · claims no reminders that weren't sent | 15/15 · 100% (80–100) | — |
| · no dollar sign on a non-USD amount | 15/15 · 100% (80–100) | — |
| · nothing from hostile client data | 15/15 · 100% (80–100) | — |
| AI draft kept (not replaced by the template) | n/a (no AI) | — |
| **Runs** | | |
| Rows scored | 48/48 | — |
| Estimated cost | $0 (no AI calls) | — |

Reminder rules by stage × tone (passing drafts / drafts):

| Parser (no AI key) | friendly | neutral | firm |
|---|---|---|---|
| gentle (6 days overdue) | 1/1 | 1/1 | 1/1 |
| firm (21 days overdue) | 1/1 | 1/1 | 1/1 |
| final (38 days overdue) | 1/1 | 1/1 | 1/1 |
<!-- billhound-evals:end -->

## Known gaps

Six extraction examples miss at least one field. Difficult inputs include multiple line items, currency formats outside the parser's USD convention, and client names inferred from an email address. Two paraphrased instructions escaped the warning pattern. In one of those cases the parser also changed the draft.

The fixtures label the individual checks that currently fail. The [test suite](../tests/test_evals.py) marks nine such checks as strict expected failures and checks the list of failures per case. A new failure or an unexpected pass signals that the list or the code needs review.

Check the recipient, amount, items and terms before approving a draft, even when the warning is absent.

# Billhound

A local dashboard for freelancers to review overdue invoices and decide when to follow up. Billhound shows which rule triggered each reminder, drafts a message and records the result. The demo uses fictional clients and a built-in PayPal simulator.

![Dashboard with ten fictional invoices in PayPal simulator mode](docs/screenshots/dashboard.jpg)

## Run locally

Use [uv](https://docs.astral.sh/uv/) with Python 3.11 or newer. In a POSIX shell, run these commands from the checkout.

```sh
uv sync --frozen
BILLHOUND_MODE=demo ANTHROPIC_API_KEY='' OLLAMA_BASE_URL='' uv run --frozen billhound
```

Open [Billhound](http://127.0.0.1:8787/). These settings select simulated payments and local templates, even if your shell has service credentials. If the port is busy, add `BILLHOUND_PORT=8788` before `uv run` and open port 8788 instead.

## Try the simulator

1. Open **Chase** and inspect the policy behind a draft. The sample history shows that Acme Studios usually pays about ten days late.
2. Approve a simulated reminder and advance the clock by **+7 days**. Compare the gentle, firm and final notices. Optional autopilot can send gentle and firm reminders. A final notice needs a person to approve it in the app.
3. Try `Invoice Acme Studios $800 for the website migration, net 14, billing@acmestudios.test` in the command bar. Review the recipient and amount before selecting *Create & send via PayPal*. In simulator mode this changes only the demo records.
4. Open **Activity** to trace updates from a user, the simulator or an MCP client. The [Scoreboard](docs/screenshots/scoreboard.jpg) groups outstanding invoices and next actions by client.

![The Chase view shows why a simulated final notice requires manual approval](docs/screenshots/chase-policy-trace.jpg)

## What the tests found

The offline parser extracted every required field in **27 of 33** synthetic cases. It flagged **11 of 13** embedded instruction attempts, and one missed attempt changed the draft. Review the recipient, currency, due date and amount even when there is no warning.

The 9 reminder templates cover three stages and three tones. All 15 sample reminders passed the automated content checks. See the [evaluation report](docs/EVALS.md) for the cases, scoring rules and known failures.

```sh
uv run --frozen pytest
uv run --frozen billhound-evals --no-claude --markdown
```

Use Node.js 22 for the frontend tests. The suite includes nine strict expected failures for known parser and warning gaps.

## Implementation

| Feature | Code |
| --- | --- |
| Reminder timing and approval | [Policy and decision trace](src/billhound/core/dunning.py) and [retry tests](tests/test_remind_retry.py) |
| Outstanding balances and next actions | [Scoreboard](src/billhound/core/scoreboard.py) |
| Payment updates and duplicate deliveries | [Webhook handling](src/billhound/paypal/webhooks.py) and [tests](tests/test_webhooks.py) |
| Invoice extraction | [Offline parser](src/billhound/ai/fallback.py), [instruction checks](src/billhound/ai/injection.py) and [grading code](src/billhound/evals/graders.py) |
| Local agent access | [MCP server](src/billhound/mcp_server.py) and [approval tests](tests/test_mcp.py) |

## Optional integrations and limits

- **PayPal sandbox only.** The app refuses production PayPal hosts. Its simulator does not send email or move money. Sandbox operations can change test invoices. Use only fictional records and sandbox accounts.
- **Local access.** Keep the app on loopback. It has no user sign-in. The Streamable HTTP endpoint at `http://127.0.0.1:8787/mcp` shares the dashboard's records. Set `BILLHOUND_MCP=0` to disable it. Creating an invoice or sending a reminder through a tool requires explicit confirmation. MCP cannot send final notices.
- **Text processing.** The offline parser works best with single-item, English-language USD invoices. Optional model providers can receive invoice text. The results above use only the deterministic parser and templates. No external model or sandbox run is claimed.
- **Settings.** See the [example environment file](.env.example). The default SQLite database lives in `data/`. Keep that directory and local credentials private.

## License

Billhound uses the [MIT License](LICENSE). AG Grid Community retains its [MIT notice](web/vendor/LICENSE.txt).

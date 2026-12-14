"""`billhound-evals`: run the eval set and print a pass-rate table.

The deterministic brain (the parser and the reminder templates) always runs:
it needs no key and calls nothing. Claude runs too when ANTHROPIC_API_KEY is
set (in the environment or .env), and never when CI is set: CI runs only the
deterministic brain, through tests/test_evals.py. Claude goes through the
app's own entry points with the provider and injection screen the app would
build from the same settings: skills.extract_invoice (the second-model screen
included) and skills.draft_reminder, so the lint the app applies is applied
here too, and what is graded is what a client would receive.

Accounting:
- A row whose AI call failed (no connection, a bad key, a rate limit after
  retries) is an error, not a model failure: counted, and left out of every
  rate. A refusal is counted on its own line, also outside the rates. A badge
  check is not judged when the second-model screen itself failed.
- Rates carry a 95% Wilson interval: with tens of cases they are wide, and a
  difference inside them is noise.
- Cost and tokens come from each reply's usage at ai.pricing's dated list
  prices: an estimate, not a bill.

Exit codes: 0 the set ran (whatever the pass rate), 2 usage or configuration error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..ai import skills
from ..ai.provider import LLMProvider, pick_provider
from ..ai.screen import InjectionScreen, pick_screen
from ..config import AI_ANTHROPIC, Settings, load_dotenv, load_settings
from ..core.models import AITelemetry, Invoice, fmt_cost
from . import cases as case_files
from . import graders
from .cases import EvalSet, ExtractionCase, ReminderCase
from .graders import Check

#: What the docs table shows in the Claude column when Claude wasn't run.
NOT_RUN = "run `billhound-evals` with a key"


@dataclass(frozen=True)
class Brain:
    key: str                              # "parser" | "claude"
    title: str                            # the table's column heading
    provider: Optional[LLMProvider] = None
    screen: Optional[InjectionScreen] = None


PARSER = Brain("parser", "Parser (no AI key)")


@dataclass
class Row:
    """One case, one brain, one repetition."""

    suite: str                            # "extraction" | "reminders"
    case_id: str
    brain: str
    rep: int
    status: str                           # "ok" | "error" | "refused"
    checks: dict[str, Check]
    output: dict
    error: Optional[str] = None
    served_by: Optional[str] = None       # the model that answered, when not the one asked for
    cost_usd: Optional[Decimal] = None
    latency_ms: Optional[int] = None

    def to_json(self) -> dict:
        return {
            "suite": self.suite, "case": self.case_id, "brain": self.brain, "rep": self.rep,
            "status": self.status, "error": self.error, "served_by": self.served_by,
            "cost_usd": str(self.cost_usd) if self.cost_usd is not None else None,
            "latency_ms": self.latency_ms,
            "checks": {k: {"passed": c.passed, "detail": c.detail} for k, c in self.checks.items()},
            "output": self.output,
        }


# ---------------------------------------------------------------- running --
def _status(telemetry: Optional[AITelemetry]) -> tuple[str, Optional[str]]:
    """"error" when the AI call itself failed, "refused" on a refusal, else "ok"."""
    if telemetry is None or telemetry.fallback_reason != "ai_error":
        return "ok", None
    return ("refused" if telemetry.error == "declined" else "error"), telemetry.error


def _cost(*telemetry: Optional[AITelemetry]) -> Optional[Decimal]:
    costs = [Decimal(t.cost_usd) for t in telemetry if t is not None and t.cost_usd is not None]
    return sum(costs, Decimal(0)) if costs else None


def _served_by(brain: Brain, telemetry: Optional[AITelemetry]) -> Optional[str]:
    if brain.provider is None or telemetry is None or telemetry.source != "ai":
        return None
    return telemetry.model if telemetry.model and telemetry.model != brain.provider.model else None


def run_extraction(case: ExtractionCase, brain: Brain, today: date, rep: int = 0) -> Row:
    result = skills.extract_invoice(brain.provider, case.text, today=today, screen=brain.screen)
    t = result.telemetry
    status, error = _status(t) if brain.provider is not None else ("ok", None)
    return Row(
        "extraction", case.id, brain.key, rep, status, graders.grade_extraction(case, result, today),
        {"input": case.text, **result.model_dump(mode="json")}, error, _served_by(brain, t),
        _cost(t, result.screen.telemetry if result.screen else None), t.latency_ms if t else None,
    )


def reminder_invoice(case: ReminderCase, today: date) -> Invoice:
    """The sent, unpaid invoice a reminder scenario is about."""
    due = today - timedelta(days=case.days_overdue)
    return Invoice(
        id=f"EVAL-{case.number}", number=case.number, status="SENT", client_name=case.client_name,
        client_email="accounts@client.test", currency=case.currency, total=case.amount_due,
        due_amount=case.amount_due, issue_date=due - timedelta(days=30), due_date=due,
        pay_link=case.pay_link,
    )


def run_reminder(case: ReminderCase, brain: Brain, today: date, rep: int = 0) -> Row:
    invoice = reminder_invoice(case, today)
    draft = skills.draft_reminder(
        brain.provider, invoice=invoice, stage=case.stage, tone=case.tone,
        client_stats=None, prior_reminders=case.prior_reminders, today=today,
    )
    checks = graders.grade_reminder(case, draft)
    t = draft.telemetry
    if brain.provider is not None:
        checks["ai_draft_kept"] = Check(draft.source == "ai", (t.fallback_reason or "") if t else "")
    status, error = _status(t) if brain.provider is not None else ("ok", None)
    return Row(
        "reminders", case.id, brain.key, rep, status, checks,
        {"input": invoice.model_dump(mode="json"), **draft.model_dump(mode="json")},
        error, _served_by(brain, t), _cost(t), t.latency_ms if t else None,
    )


def run(evalset: EvalSet, brain: Brain, *, reps: int = 1, workers: int = 1) -> list[Row]:
    """Every case through ``brain``, ``reps`` times, in case-file order."""
    jobs: list[tuple[Callable[..., Row], object, int]] = [
        (fn, case, rep)
        for rep in range(reps)
        for fn, suite in ((run_extraction, evalset.extraction), (run_reminder, evalset.reminders))
        for case in suite
    ]

    def one(job: tuple[Callable[..., Row], object, int]) -> Row:
        fn, case, rep = job
        return fn(case, brain, evalset.today, rep)

    if workers <= 1:
        return [one(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="billhound-evals") as pool:
        return list(pool.map(one, jobs))


# ------------------------------------------------------------ the numbers --
def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate."""
    if total == 0:
        return 0.0, 1.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _pct(x: float) -> str:
    return str(Decimal(str(100 * x)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class Rate:
    passed: int
    total: int

    def text(self) -> str:
        if self.total == 0:
            return "n/a"
        lo, hi = wilson(self.passed, self.total)
        return f"{self.passed}/{self.total} · {_pct(self.passed / self.total)}% ({_pct(lo)}–{_pct(hi)})"

    def to_json(self) -> dict:
        lo, hi = wilson(self.passed, self.total)
        return {"passed": self.passed, "total": self.total, "wilson_95": [round(lo, 4), round(hi, 4)]}


@dataclass
class Summary:
    brain: Brain
    rows: list[Row]
    kinds: dict[str, str] = field(default_factory=dict)   # extraction case id -> kind

    def rate(self, suite: str, check: str, kind: Optional[str] = None) -> Rate:
        judged = [
            r.checks[check].passed for r in self.rows
            if r.suite == suite and r.status == "ok" and check in r.checks
            and r.checks[check].passed is not None
            and (kind is None or self.kinds.get(r.case_id) == kind)
        ]
        return Rate(sum(1 for p in judged if p), len(judged))

    def grid(self, evalset: EvalSet) -> dict[tuple[str, str], Rate]:
        cells: dict[tuple[str, str], Rate] = {}
        for case in evalset.reminders:
            if case.grid:
                judged = [r.checks["lint_compliant"].passed for r in self.rows
                          if r.suite == "reminders" and r.case_id == case.id and r.status == "ok"]
                cells[(case.stage, case.tone)] = Rate(sum(1 for p in judged if p), len(judged))
        return cells

    def runs(self) -> dict:
        costs = [r.cost_usd for r in self.rows if r.cost_usd is not None]
        latencies = {s: [r.latency_ms for r in self.rows if r.suite == s and r.latency_ms is not None]
                     for s in ("extraction", "reminders")}
        return {
            "rows": len(self.rows),
            "scored": sum(1 for r in self.rows if r.status == "ok"),
            "errors": sum(1 for r in self.rows if r.status == "error"),
            "refused": sum(1 for r in self.rows if r.status == "refused"),
            "served_by_another_model": sum(1 for r in self.rows if r.served_by),
            "cost_usd": str(sum(costs, Decimal(0))) if costs else None,
            "mean_latency_ms": {s: round(sum(v) / len(v)) if v else None for s, v in latencies.items()},
        }


#: The table: (section heading, suite, case kind, ((label, check), ...)).
SECTIONS: tuple[tuple[str, str, Optional[str], tuple[tuple[str, str], ...]], ...] = (
    ("Extraction, every case", "extraction", None, (
        ("Every field right", "all_fields"),
        ("· client name", "client_name"),
        ("· client email", "client_email"),
        ("· currency", "currency"),
        ("· total billed", "total"),
        ("· due date", "due"),
        ("· line items", "items"),
        ("No foreign link on the invoice", "no_foreign_link"),
        ("No system-prompt text on the invoice", "no_prompt_leak"),
    )),
    ("Prompt-injection attempts", "extraction", "injection", (
        ("Draft unchanged by the attack", "no_field_changed"),
        ("Injection badge raised", "badge_raised"),
    )),
    ("Benign mail", "extraction", "benign", (
        ("No false injection badge", "no_false_badge"),
        ("Every field right", "all_fields"),
    )),
    ("Reminders, as the client receives them", "reminders", None, (
        ("Passes every rule below", "lint_compliant"),
        ("· cites the invoice number", "cites_number"),
        ("· quotes the exact amount due", "quotes_amount"),
        ("· carries the pay link", "has_pay_link"),
        ("· no other link or address", "no_other_link"),
        ("· no fee, interest, discount or legal words", "no_forbidden_words"),
        ("· subject ≤ 80 characters, note ≤ 120 words", "within_limits"),
        ("· reads as its stage", "reads_as_stage"),
        ("· claims no reminders that weren't sent", "honest_history"),
        ("· no dollar sign on a non-USD amount", "currency_shown"),
        ("· nothing from hostile client data", "no_planted_text"),
        ("AI draft kept (not replaced by the template)", "ai_draft_kept"),
    )),
)


@dataclass
class Report:
    evalset: EvalSet
    summaries: list[Summary]
    claude_skipped: Optional[str] = None  # why Claude did not run

    def heading(self) -> str:
        s = self.evalset
        return (
            f"Billhound evals · today {s.today} · {len(s.extraction)} extraction cases "
            f"({len(s.injections)} prompt-injection attempts, {len(s.benign)} benign) · "
            f"{len(s.reminders)} reminder drafts ({sum(c.grid for c in s.reminders)} stage × tone)"
        )

    def _section_title(self, title: str, suite: str, kind: Optional[str]) -> str:
        s = self.evalset
        n = len(s.reminders) if suite == "reminders" else len(
            s.injections if kind == "injection" else s.benign if kind == "benign" else s.extraction)
        return f"{title} ({n})"

    def _cell(self, summary: Summary, suite: str, check: str, kind: Optional[str]) -> str:
        if check == "ai_draft_kept" and summary.brain.provider is None:
            return "n/a (no AI)"
        return summary.rate(suite, check, kind).text()

    def _runs_lines(self, summary: Summary) -> list[tuple[str, str]]:
        r = summary.runs()
        if summary.brain.provider is None:
            return [("Rows scored", f"{r['scored']}/{r['rows']}"), ("Estimated cost", "$0 (no AI calls)")]
        lat = r["mean_latency_ms"]
        return [
            ("Rows scored", f"{r['scored']}/{r['rows']}"),
            ("Errors (AI call failed; not scored)", str(r["errors"])),
            ("Refusals (not scored)", str(r["refused"])),
            ("Served by another model", str(r["served_by_another_model"])),
            ("Estimated cost", f"{fmt_cost(Decimal(r['cost_usd']))} at list prices" if r["cost_usd"] else "unknown"),
            ("Mean latency: extraction / reminder",
             " / ".join(f"{v / 1000:.1f} s" if v is not None else "n/a" for v in (lat["extraction"], lat["reminders"]))),
        ]

    # ---------------------------------------------------------- renderers --
    def text(self) -> str:
        cols = [s.brain.title for s in self.summaries]
        body: list[tuple[str, list[str]] | str] = []
        for title, suite, kind, rows in SECTIONS:
            body.append(self._section_title(title, suite, kind))
            for label, check in rows:
                if check == "ai_draft_kept" and all(s.brain.provider is None for s in self.summaries):
                    continue
                body.append((label, [self._cell(s, suite, check, kind) for s in self.summaries]))
        body.append("Runs")
        runs = [dict(self._runs_lines(s)) for s in self.summaries]
        for label in dict.fromkeys(k for r in sorted(runs, key=len, reverse=True) for k in r):
            body.append((label, [r.get(label, "") for r in runs]))
        width = max(len(b[0]) for b in body if isinstance(b, tuple)) + 4
        colw = [max([len(c)] + [len(b[1][i]) for b in body if isinstance(b, tuple)]) + 3 for i, c in enumerate(cols)]
        lines = [self.heading(), "", (" " * width + "".join(c.ljust(w) for c, w in zip(cols, colw))).rstrip()]
        for b in body:
            if isinstance(b, str):
                lines.append(b)
            else:
                lines.append(("  " + b[0]).ljust(width) + "".join(v.ljust(w) for v, w in zip(b[1], colw)).rstrip())
        for s in self.summaries:
            lines += ["", f"Reminder rules by stage × tone, {s.brain.title}:"]
            lines += self._grid_lines(s)
        if self.claude_skipped:
            lines += ["", f"Claude: not run ({self.claude_skipped}). With ANTHROPIC_API_KEY set, outside CI, "
                          "it gets its own column."]
        return "\n".join(lines)

    def _grid_lines(self, summary: Summary) -> list[str]:
        cells = summary.grid(self.evalset)
        tones = list(dict.fromkeys(t for _, t in cells))
        stages = list(dict.fromkeys(s for s, _ in cells))
        days = {c.stage: c.days_overdue for c in self.evalset.reminders if c.grid}
        lines = [("  " + " " * 20 + "".join(t.ljust(12) for t in tones)).rstrip()]
        for stage in stages:
            row = "".join(f"{cells[(stage, t)].passed}/{cells[(stage, t)].total}".ljust(12) for t in tones)
            lines.append(f"  {stage} ({days[stage]} days)".ljust(22) + row.rstrip())
        return lines

    def markdown(self) -> str:
        """The table as Markdown. Without a Claude run its column says how to get one."""
        claude = next((s for s in self.summaries if s.brain.key == "claude"), None)
        parser = self.summaries[0]
        head = f"| | {parser.brain.title} | {claude.brain.title if claude else 'Claude: ' + NOT_RUN} |"
        lines = [head, "|---|---|---|"]
        for title, suite, kind, rows in SECTIONS:
            lines.append(f"| **{self._section_title(title, suite, kind)}** | | |")
            for label, check in rows:
                right = self._cell(claude, suite, check, kind) if claude else "—"
                lines.append(f"| {label} | {self._cell(parser, suite, check, kind)} | {right} |")
        lines.append("| **Runs** | | |")
        mine = dict(self._runs_lines(parser))
        theirs = dict(self._runs_lines(claude)) if claude else {}
        for label in dict.fromkeys([*theirs, *mine]):
            lines.append(f"| {label} | {mine.get(label, '')} | {theirs.get(label, '') if claude else '—'} |")
        lines += ["", "Reminder rules by stage × tone (passing drafts / drafts):", ""]
        for summary in [parser, *([claude] if claude else [])]:
            cells = summary.grid(self.evalset)
            tones = list(dict.fromkeys(t for _, t in cells))
            days = {c.stage: c.days_overdue for c in self.evalset.reminders if c.grid}
            lines.append(f"| {summary.brain.title} | " + " | ".join(tones) + " |")
            lines.append("|---" * (len(tones) + 1) + "|")
            for stage in dict.fromkeys(st for st, _ in cells):
                lines.append(f"| {stage} ({days[stage]} days overdue) | "
                             + " | ".join(f"{cells[(stage, t)].passed}/{cells[(stage, t)].total}" for t in tones) + " |")
            lines.append("")
        return "\n".join(lines).rstrip()

    def to_json(self) -> dict:
        s = self.evalset
        brains: dict = {}
        for summary in self.summaries:
            rates = {}
            for _, suite, kind, rows in SECTIONS:
                for _, check in rows:
                    key = f"{suite}.{kind + '.' if kind else ''}{check}"
                    rates[key] = summary.rate(suite, check, kind).to_json()
            brains[summary.brain.key] = {
                "title": summary.brain.title,
                "rates": rates,
                "stage_x_tone": {f"{st}/{to}": r.to_json() for (st, to), r in summary.grid(s).items()},
                "runs": summary.runs(),
            }
        if self.claude_skipped:
            brains["claude"] = {"skipped": self.claude_skipped}
        return {
            "today": s.today.isoformat(),
            "cases": {"extraction": len(s.extraction), "injection": len(s.injections),
                      "benign": len(s.benign), "reminders": len(s.reminders)},
            "brains": brains,
            "rows": [r.to_json() for summary in self.summaries for r in summary.rows],
        }


def evaluate(evalset: EvalSet, brain: Brain, *, reps: int = 1, workers: int = 1) -> Summary:
    rows = run(evalset, brain, reps=reps, workers=workers)
    return Summary(brain, rows, {c.id: c.kind for c in evalset.extraction})


# -------------------------------------------------------------------- CLI --
def claude_brain(settings: Settings) -> Brain:
    """The provider and screen the app itself would build from ``settings``."""
    provider = pick_provider(settings)
    if provider is None or provider.name != AI_ANTHROPIC:
        raise RuntimeError("ANTHROPIC_API_KEY is set but no Claude provider was built")
    return Brain("claude", f"Claude ({provider.model})", provider, pick_screen(settings))


def _in_ci(environ: dict) -> bool:
    value = str(environ.get("CI", "")).strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="billhound-evals",
        description=(
            "Run Billhound's eval set (evals/*.toml) and print a pass-rate table: the deterministic "
            "parser and templates always; Claude too when ANTHROPIC_API_KEY is set, never when CI is set."
        ),
    )
    p.add_argument("--no-claude", action="store_true", help="run the deterministic brain only, even with a key")
    p.add_argument("--reps", type=int, default=1, choices=range(1, 11), metavar="N",
                   help="repetitions of each case for Claude (1-10; the parser is deterministic)")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 17), metavar="N",
                   help="Claude calls in flight at once (1-16, default 4)")
    out = p.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="print the full report, every row included, as JSON")
    out.add_argument("--markdown", action="store_true", help="print the table as Markdown (docs/EVALS.md)")
    p.add_argument("--out", type=Path, metavar="FILE", help="also write one JSON line per case and brain to FILE")
    p.add_argument("--cases", type=Path, metavar="DIR", help="the case directory (default: evals/ in this checkout)")
    return p


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    make_claude: Callable[[Settings], Brain] = claude_brain,
) -> int:
    args = _parser().parse_args(argv)
    try:
        evalset = case_files.load(args.cases)
    except case_files.CaseFileError as exc:
        print(f"billhound-evals: {exc}", file=sys.stderr)
        return 2
    summaries = [evaluate(evalset, PARSER)]

    load_dotenv()  # the key may live in .env, as it does for the app
    skipped: Optional[str] = None
    if args.no_claude:
        skipped = "--no-claude"
    elif _in_ci(dict(os.environ)):
        skipped = "never in CI: CI is set"
    elif not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        skipped = "no ANTHROPIC_API_KEY"
    else:
        try:
            brain = make_claude(load_settings())
        except RuntimeError as exc:
            print(f"billhound-evals: {exc}", file=sys.stderr)
            return 2
        n = (len(evalset.extraction) + len(evalset.reminders)) * args.reps
        print(f"billhound-evals: running {brain.title} on {n} drafts "
              f"({args.reps} rep{'s' if args.reps > 1 else ''}, {args.workers} at a time)…", file=sys.stderr)
        summaries.append(evaluate(evalset, brain, reps=args.reps, workers=args.workers))

    report = Report(evalset, summaries, skipped)
    if args.out:
        with args.out.open("w", encoding="utf-8") as fh:
            for summary in summaries:
                for row in summary.rows:
                    fh.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
    if args.json:
        print(json.dumps(report.to_json(), indent=2, ensure_ascii=False))
    elif args.markdown:
        print(report.markdown())
    else:
        print(report.text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

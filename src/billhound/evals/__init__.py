"""Billhound's eval harness: synthetic client mail, graded by code.

The cases live in ``evals/`` at the repository root: ``extraction.toml``
(client emails and one-liners, 13 of them prompt-injection attempts) and
``reminders.toml`` (every dunning stage x tone, plus hostile client data).
``cases`` loads and validates them, ``graders`` scores what a brain produced,
and ``runner`` runs a brain over the set and prints the pass-rate table: the
``billhound-evals`` command. docs/EVALS.md explains the method and records
the measured results.
"""

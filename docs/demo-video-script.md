# Demo video — shot list & narration (target 2:50, hard cap 3:00)

Judges may stop at 3:00. Front-load the product; keep architecture to one breath.
Record at 1080p+, trim dead air, no music (rules: no copyrighted audio).

**Prep before recording**
1. `uv run billhound` fresh (or press *Reset demo*) — demo mode, seeded book.
2. In a second browser profile: PayPal **sandbox** personal account inbox logged in
   (for the real-sandbox segment), and a terminal with `.env` holding sandbox keys.
3. Practice the time-travel click so the escalation moment lands fast.

| Time | On screen | Narration (speak naturally, don't read) |
|------|-----------|------------------------------------------|
| 0:00–0:14 | Title card → dashboard | "Freelancers don't lose money doing the work — they lose it asking to get paid. Awkward reminder emails, written late, or never. This is Billhound: a collections agent that lives on PayPal and does the asking for you — politely." |
| 0:14–0:32 | Dashboard: point at KPIs, aging chart, invoice table (sort, quick-filter) | "One screen: what's outstanding, what's overdue and how badly, and every PayPal invoice in a live table. This is running in demo mode — a built-in PayPal simulator — so you can try everything with zero keys. Same app, real sandbox, one `.env` away." |
| 0:32–1:02 | New invoice: paste the sample client email → *Draft invoice* → review card → *Create & send via PayPal* | "Billhound turns words into invoices. I paste the client's actual email… it extracts the client, the line items, the terms — and shows me *everything* for review. Nothing is sent until I approve. One click, and that's a real PayPal invoice on its way." |
| 1:02–1:50 | Chase queue: stage chip, AI draft + rationale, tone switch friendly→firm + *Redraft*, then *Approve & send*. Click *+7 days* in the demo ribbon, reopen queue → stage escalated | "Here's the agent. Acme is ten days late, so Billhound drafted a gentle nudge — and explains *why*: the stage, the history, this client usually pays nine days late. I can change the tone… or just approve. It sends through PayPal's own reminder API. Now watch — I'll time-travel the demo a week ahead… and the same invoice escalates to a firmer stage. The policy is code: frequency caps, stop conditions, a hard max. The AI only writes the words — and there's an autopilot switch when you trust it." |
| 1:50–2:10 | Clients page: grades A–F, Nimbus Labs card | "Every client gets a risk grade from a formula you can read — average lateness, late ratio, money at risk. Nimbus Labs here is… a known problem." |
| 2:10–2:25 | Brief page | "And a weekly brief, written only from the numbers on the dashboard — the model isn't allowed to invent a single figure." |
| 2:25–2:48 | Terminal: restart with sandbox `.env` → badge says *PayPal sandbox* → send a small invoice → cut to real sandbox payer account → invoice received → pay it → dashboard flips to PAID | "Same product, real PayPal sandbox: the invoice lands in a real PayPal account… I'll pay it as the client… and Billhound sees it instantly. Paid." |
| 2:48–3:00 | Dashboard, slow zoom on the dog + tagline | "Merchant-side agentic commerce: an agent that doesn't *spend* your money — it collects it. Billhound. You did the work. Get paid." |

**Cut-down priorities if over 3:00:** shorten 0:14 tour, drop the tone-switch beat,
tighten narration — never cut the sandbox proof or the time-travel escalation.

**Upload:** YouTube, public, link on the Devpost form. Title: "Billhound — AI
collections agent on PayPal (PayPal AI Hackathon)".

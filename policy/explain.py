"""Turn a decision packet into words. The template always works; an LLM
version is used only when the critic passes it."""
from __future__ import annotations

import json

from critic.checks import check

SYSTEM = (
    "You explain an investment decision packet to its owner in plain English. "
    "Use ONLY the numbers, fund names and reason codes in the packet; never compute "
    "or add a number, never add or drop a fund, never suggest a sale the packet does not "
    "contain. If the packet proposes a sale, mention its tax. Keep it under 180 words. "
    "End with the packet's disclaimer.")

REASON_TEXT = {
    "TOP_QUINTILE": "top fifth of its category", "SORTINO_TOP_QUARTILE": "strong downside-adjusted returns",
    "LOW_DOWN_CAPTURE": "falls less than the benchmark in bad months",
    "BEATS_BENCHMARK_ROLLING": "beat the benchmark in most rolling years",
    "LOW_TER": "cheap for its category", "HIGH_TER": "expensive for its category",
    "SHORT_HISTORY": "only 3 years of history",
}


def template(packet: dict) -> str:
    lines = [f"Portfolio Rs {packet['portfolio_value']:,.0f} as of {packet['as_of']} "
             f"(risk profile: {packet['risk_profile']})."]
    for p in packet["plans"]:
        for b in p["buckets"]:
            if b["breach"]:
                lines.append(f"{p['goal']}: {b['bucket']} is {b['current']:.0%} vs target {b['target']:.0%}.")
        for s in p["sells"]:
            lines.append(f"Sell Rs {s['amount']:,.0f} of {s['name']} (about Rs {s['est_gain_realised']:,.0f} "
                         "of gain realised; check tax and exit load first).")
        for n in p["notes"]:
            if n.startswith("SELL_BLOCKED_AT_LOSS"):
                lines.append(f"{p['goal']}: no sale suggested from loss-making holdings (sell_only_at_profit).")
    for s in packet["suggestions"]:
        if not s["candidates"]:
            lines.append(f"Rs {s['amount']:,.0f} for {s['bucket']}: no eligible fund with enough history yet.")
            continue
        top = s["candidates"][0]
        why = ", ".join(REASON_TEXT[r] for r in top["reasons"] if r in REASON_TEXT) or "best score in its category"
        lines.append(f"Put Rs {s['amount']:,.0f} into {s['bucket']}: {top['name']} "
                     f"(rank {top['rank']} of {top['peers']}; {why}).")
    watch = {"DEEP_DRAWDOWN": "far below its 52-week high", "MOMENTUM_WEAK": "lagging the index",
             "BELOW_200D_AVERAGE": "below its 200-day average", "ILLIQUID": "thinly traded",
             "HIGH_VOLATILITY": "very volatile"}
    for r in packet.get("satellite_review", []):
        notes = [watch[c] for c in r["reasons"] if c in watch]
        if notes:
            lines.append(f"Watch {r['name']}: " + ", ".join(notes) + ".")
    for f in packet["flags"]:
        lines.append(f"Flag: {f['name']} is below cost ({f['flag']}).")
    lines.append(packet["disclaimer"])
    return "\n".join(lines)


AMOUNT_KEYS = {"portfolio_value", "total_value", "value", "amount", "new_money", "est_gain_realised",
               "unrealised_loss", "unrealised_gain", "invest_this_month"}


def mask(packet: dict) -> tuple[dict, dict[str, str]]:
    """Replace rupee amounts with tokens like [AMT3] so only percentages, ranks and
    public fund data leave the machine. Returns (masked copy, token -> text)."""
    tokens: dict[str, str] = {}

    def walk(x, key=None):
        if isinstance(x, dict):
            return {k: walk(v, k) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, key) for v in x]
        if key in AMOUNT_KEYS and isinstance(x, (int, float)) and not isinstance(x, bool):
            t = f"[AMT{len(tokens) + 1}]"
            tokens[t] = f"Rs {x:,.0f}"
            return t
        return x
    return walk(packet), tokens


def unmask(text: str, tokens: dict[str, str]) -> str:
    for t, v in tokens.items():
        text = text.replace(f"Rs {t}", v).replace(t, v)
    return text


def explain(packet: dict, llm=None) -> dict:
    """llm: callable(system, user) -> str, or None for the template only.
    The LLM sees a masked packet; its text is unmasked locally, then checked."""
    if llm is not None:
        try:
            masked, tokens = mask(packet)
            text = unmask(llm(SYSTEM + " Amounts appear as tokens like [AMT1]; copy them exactly.",
                              json.dumps(masked, default=str)), tokens)
            verdict = check(text, packet)
            if verdict["ok"]:
                return {"text": text, "source": "llm", "critic": verdict}
            return {"text": template(packet), "source": "template", "critic": verdict}
        except Exception as e:  # noqa: BLE001 - any LLM failure falls back
            return {"text": template(packet), "source": "template", "critic": {"ok": False, "problems": [str(e)]}}
    return {"text": template(packet), "source": "template", "critic": {"ok": True, "problems": []}}


def gemini_llm(model: str | None = None):  # pragma: no cover - needs Google Cloud
    """Gemini on Vertex AI via google-genai; returns None when unavailable."""
    import os
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None
    if not (os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GEMINI_API_KEY")):
        return None
    client = genai.Client(vertexai=bool(os.getenv("GOOGLE_CLOUD_PROJECT")),
                          project=os.getenv("GOOGLE_CLOUD_PROJECT"),
                          location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"))
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    def call(system: str, user: str) -> str:
        r = client.models.generate_content(model=model, contents=user,
                                           config=types.GenerateContentConfig(system_instruction=system,
                                                                              temperature=0))
        return r.text or ""
    return call

"""The critic: an explanation may only restate the decision packet.

  * numbers: every number in the text must exist in the packet (as stored,
    as a percentage of a stored fraction, or rounded to whole rupees);
  * sells: the text may mention selling only if the packet proposes a sale,
    and then it must mention tax;
  * names: any AMFI scheme code quoted must be in the packet.
Any failure means the caller falls back to the template explanation.
"""
from __future__ import annotations

import re

NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def allowed_numbers(packet: dict) -> set[float]:
    out: set[float] = set()
    for v in _walk(packet):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            if isinstance(v, str):
                out.update(float(n.replace(",", "")) for n in NUM.findall(v))
            continue
        for x in (v, v * 100):
            for nd in (0, 1, 2):
                out.add(round(x, nd))
        if abs(v) >= 1000:                         # "Rs 1.2 lakh" style
            out.add(round(v / 1e5, 1))
            out.add(round(v / 1e5, 2))
    return out


def check(text: str, packet: dict) -> dict:
    allowed = allowed_numbers(packet)
    bad = []
    for n in NUM.findall(text):
        x = float(n.replace(",", ""))
        nd = len(n.split(".")[1]) if "." in n else 0
        if x in allowed or round(x, nd) in allowed:
            continue
        if x <= 12 and nd == 0:                   # small counts ("3 funds", "12 months")
            continue
        bad.append(n)
    problems = [f"number not in packet: {n}" for n in bad]
    has_sells = any(p["sells"] for p in packet.get("plans", []))
    if re.search(r"\bsell|redeem|exit\b", text, re.I) and not has_sells:
        if not re.search(r"\b(no|not|never|don't|do not)\b[^.]*\b(sell|redeem|exit)", text, re.I):
            problems.append("mentions selling but the packet proposes no sale")
    if has_sells and not re.search(r"\btax", text, re.I):
        problems.append("proposes a sale without mentioning tax")
    codes = {str(c["scheme_code"]) for s in packet.get("suggestions", []) for c in s["candidates"]}
    for code in re.findall(r"\b1\d{5}\b", text):
        if code not in codes:
            problems.append(f"scheme code not in packet: {code}")
    return {"ok": not problems, "problems": problems}

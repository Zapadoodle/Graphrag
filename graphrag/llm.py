"""Stage 6: grounded answer generation (Anthropic API if configured; extractive fallback)."""
import os

SYSTEM = ("You are a code assistant. Answer ONLY from the provided code context and graph relationships. "
          "Cite evidence as file:start-end. If the context is insufficient, say so. Be concise and concrete.")


def _format_context(res):
    parts = []
    for c in res["contexts"]:
        parts.append(f"### {c['type']} {c['name']}  [{c['file']}:{c['start']}-{c['end']}]\n"
                     f"retrieved because: {'; '.join(c['reasons']) or 'ranked'}\n```\n{c['code'][:1800]}\n```")
    return "\n\n".join(parts)


def extractive_answer(res):
    ctx = res["contexts"]
    if not ctx:
        return "No relevant code found."
    lines = []
    if res["intent"] == "impact":
        dep = [c for c in ctx if any(r.startswith("depends on") for r in c["reasons"])]
        anchor = ctx[0]["name"] if ctx else "the target"
        lines.append(f"Changing **{anchor}** may affect {len(dep)} dependent entit{'y' if len(dep)==1 else 'ies'}:")
        for c in dep:
            lines.append(f"- `{c['name']}` ({c['file']}:{c['start']}-{c['end']}) - {next(r for r in c['reasons'] if r.startswith('depends on'))}")
        if not dep:
            lines.append("- No callers/importers found in the graph (dynamic calls are not detected).")
    else:
        lines.append("Most relevant code:")
        for c in ctx[:5]:
            lines.append(f"- `{c['name']}` ({c['file']}:{c['start']}-{c['end']}) - {', '.join(c['reasons'][:2])}")
    lines.append("\n_(Set ANTHROPIC_API_KEY in .env for a full LLM-written explanation.)_")
    return "\n".join(lines)


def answer(query, res):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return {"text": extractive_answer(res), "mode": "extractive"}
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"), max_tokens=1200, system=SYSTEM,
            messages=[{"role": "user", "content":
                       f"Question: {query}\nDetected intent: {res['intent']}\n\nContext:\n{_format_context(res)}"}])
        return {"text": "".join(b.text for b in msg.content if b.type == "text"), "mode": "llm"}
    except Exception as e:
        return {"text": extractive_answer(res) + f"\n\n(LLM call failed: {type(e).__name__}: {e})", "mode": "extractive"}

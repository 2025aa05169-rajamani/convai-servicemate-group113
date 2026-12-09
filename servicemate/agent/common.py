"""Small helpers shared by the ReAct agent and the baseline. Owner: M1."""
import json
import re

from servicemate.contracts import ToolResult


def _loads_lenient(s: str):
    """json.loads, then a light repair: comments, trailing commas, `null (hint text)`, single quotes."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    t = re.sub(r"//[^\n]*", "", s)                                   # // comments
    t = re.sub(r"(null|true|false)\s*\([^)\n]*\)", r"\1", t)         # null (YYYY-MM-DD) -> null
    t = re.sub(r"\"\s*\([^)\n]*\)", '"', t)                          # "value" (note) -> "value"
    t = re.sub(r",\s*([}\]])", r"\1", t)                             # trailing commas
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def parse_json_object(text: str) -> dict | None:
    """Extract the first JSON object from model text (tolerates ```json fences, chatter, several objects,
    comments and trailing commas)."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    obj = _loads_lenient(text)
    if isinstance(obj, dict):
        return obj
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):                               # first parseable object wins
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)                  # last resort: repair the widest span
    if m:
        obj = _loads_lenient(m.group(0))
        if isinstance(obj, dict):
            return obj
    return None


def canonical(tool: str, args: dict) -> str:
    return tool + ":" + json.dumps(args or {}, sort_keys=True)


def observation(res: ToolResult, max_chars: int = 600) -> str:
    """Compact JSON the model sees after a tool call (long data is truncated; budget manager may cut more)."""
    obs = {"ok": res.ok}
    if res.data:
        obs["data"] = res.data
    if not res.ok:
        obs["error_code"], obs["error"] = res.error_code, res.error
        obs["hint"] = ("Do not repeat this call. Change the arguments, use a different tool, "
                       "or tell the customer honestly what went wrong.")
    if res.duplicate:
        obs["duplicate"] = True
    if res.needs_confirmation:
        obs["awaiting_customer_confirmation"] = True
    s = json.dumps(obs, ensure_ascii=False)
    return s if len(s) <= max_chars else s[:max_chars] + '..."}'


def simple_build(parts: dict) -> list[dict]:
    """Fallback prompt assembly (no budget control) used only when no PromptBudget is available."""
    msgs = [{"role": "system", "content": parts.get("system", "")}]
    if parts.get("tools"):
        msgs.append({"role": "system", "content": "Tools: " + json.dumps(parts["tools"])})
    if parts.get("state"):
        msgs.append({"role": "system", "content": "Conversation state: " + parts["state"]})
    if parts.get("memory"):
        msgs.append({"role": "system", "content": "Customer memory: " + json.dumps(parts["memory"])})
    msgs += parts.get("history", [])
    msgs.append({"role": "user", "content": parts.get("user", "")})
    msgs += parts.get("scratchpad", [])
    return msgs

"""Own improvement: pre-response grounding verifier. Owner: M4 (with M2 for templates)."""


class Verifier:
    def check_reply(self, reply: str, tool_results: list) -> tuple[bool, str]:
        """Return (ok, safe_reply).

        TODO[M4]: extract claims (booked/cancelled/visit id/date) and verify each against successful
                  tool_results of THIS turn. On mismatch -> template reply stating what really happened.
        TODO[M4]: log event=verify with passed/failed (false-success rate metric).
        """
        raise NotImplementedError

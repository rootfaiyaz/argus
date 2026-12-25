"""Per-engagement coverage checklist and findings, persisted to disk.

This is the durable record of what has been tested and what was found. It lives
in its own JSON file (one per session) so it survives context compaction — the
chat history can be summarized lossily, but the inventory and findings here are
never lost, which is what makes vuln coverage consistent run-to-run.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

COVERAGE_STATUSES = ("todo", "tested", "gated", "vuln", "na")
SEVERITIES = ("info", "low", "medium", "high", "critical")
_STATUS_MARK = {"todo": "·", "tested": "✓", "gated": "✓", "vuln": "!", "na": "–"}
_SEV_ORDER = {s: i for i, s in enumerate(SEVERITIES)}  # higher index = more severe


class Engagement:
    def __init__(self, path: Path):
        self.path = path
        # Shared between the orchestrator and a background worker, so mutations
        # and saves are guarded by a lock.
        self._lock = threading.Lock()
        self.coverage: list[dict] = []   # {item, status, note}
        self.findings: list[dict] = []   # {title, severity, evidence, repro, recommendation}
        if path.exists():
            try:
                d = json.loads(path.read_text())
                self.coverage = d.get("coverage", [])
                self.findings = d.get("findings", [])
            except (json.JSONDecodeError, OSError):
                pass

    # -- persistence ---------------------------------------------------------

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"coverage": self.coverage, "findings": self.findings,
                                   "updated": time.time()}, ensure_ascii=False))
        os.replace(tmp, self.path)

    # -- mutations -----------------------------------------------------------

    def track(self, item: str, status: str = "todo", note: str = "") -> dict:
        """Upsert a coverage item by its text."""
        if status not in COVERAGE_STATUSES:
            raise ValueError(f"status must be one of {COVERAGE_STATUSES}")
        item = item.strip()
        with self._lock:
            for row in self.coverage:
                if row["item"] == item:
                    row["status"] = status
                    if note:
                        row["note"] = note.strip()
                    self._save()
                    return row
            row = {"item": item, "status": status, "note": note.strip()}
            self.coverage.append(row)
            self._save()
            return row

    def add_finding(self, title: str, severity: str, evidence: str,
                    repro: str = "", recommendation: str = "") -> dict:
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")
        f = {"title": title.strip(), "severity": severity, "evidence": evidence.strip(),
             "repro": repro.strip(), "recommendation": recommendation.strip()}
        with self._lock:
            self.findings.append(f)
            self._save()
            return f

    # -- queries -------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        return not self.coverage and not self.findings

    def todo(self) -> list[str]:
        return [r["item"] for r in self.coverage if r["status"] == "todo"]

    def counts(self) -> dict:
        c = {s: 0 for s in COVERAGE_STATUSES}
        for r in self.coverage:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c

    # -- rendering -----------------------------------------------------------

    def render_brief(self) -> str:
        """Compact view re-injected after compaction so coverage is never lost."""
        if self.is_empty:
            return ""
        lines = ["[Engagement tracker — this survives compaction; keep using track/finding]"]
        if self.coverage:
            lines.append("Coverage:")
            for r in self.coverage:
                mark = _STATUS_MARK.get(r["status"], "?")
                note = f" — {r['note']}" if r.get("note") else ""
                lines.append(f"  {mark} [{r['status']}] {r['item']}{note}")
        if self.findings:
            lines.append(f"Findings so far ({len(self.findings)}):")
            for f in self._sorted_findings():
                lines.append(f"  [{f['severity']}] {f['title']}")
        todo = self.todo()
        if todo:
            lines.append(f"STILL TODO ({len(todo)}): test these before concluding.")
        return "\n".join(lines)

    def _sorted_findings(self) -> list[dict]:
        return sorted(self.findings, key=lambda f: _SEV_ORDER.get(f["severity"], 0), reverse=True)

    def render_report(self, title: str = "Argus engagement report") -> str:
        c = self.counts()
        out = [f"# {title}", "",
               f"Coverage: {len(self.coverage)} items "
               f"({c['vuln']} vuln, {c['tested'] + c['gated']} tested, {c['todo']} untested, "
               f"{c['na']} n/a) · {len(self.findings)} findings", ""]
        if self.findings:
            out.append("## Findings")
            for i, f in enumerate(self._sorted_findings(), 1):
                out += [f"### {i}. [{f['severity'].upper()}] {f['title']}", ""]
                if f["evidence"]:
                    out += ["**Evidence**", "", "```", f["evidence"], "```", ""]
                if f["repro"]:
                    out += ["**Reproduction**", "", f["repro"], ""]
                if f["recommendation"]:
                    out += ["**Recommendation**", "", f["recommendation"], ""]
        else:
            out += ["## Findings", "", "_None recorded._", ""]
        out.append("## Coverage checklist")
        if self.coverage:
            for r in self.coverage:
                note = f" — {r['note']}" if r.get("note") else ""
                out.append(f"- [{r['status']}] {r['item']}{note}")
        else:
            out.append("_Nothing tracked._")
        return "\n".join(out) + "\n"

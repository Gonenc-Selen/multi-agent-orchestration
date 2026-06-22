from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from core.llm_client import LLMClient
from core.schemas import Allocation

log = logging.getLogger(__name__)

_DEFAULT_RATIONALE = "Merkez: LLM çağrısı başarısız, eşit dağılım uygulandı."


class CentralAgent:
    """Nötr merkezi koordinatör — müzakereye katılan taraf, tahsisçi değil.

    propose(): bölge talep bildirimleri alır, ilk Allocation önerir (②)
    finalize(): itirazları görür, revize eder ya da gerekçeyle sabit tutar (④)
    """

    def __init__(
        self,
        agent_ids: list[str],
        llm_client: LLMClient,
        prompts_dir: str | Path = "prompts",
    ) -> None:
        self.agent_ids = agent_ids
        self._llm = llm_client
        self._jinja_env = Environment(
            loader=FileSystemLoader(str(Path(prompts_dir))),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def propose(
        self,
        round_num: int,
        requests: dict[str, str],
        demands: dict[str, float],
        capacity: float,
        season_hint: str,
    ) -> Allocation:
        """② İlk tahsis önerisi — bölge taleplerini görür."""
        vars_: dict[str, Any] = {
            "mode": "propose",
            "round_num": round_num,
            "agent_ids": self.agent_ids,
            "requests": requests,
            "demands": demands,
            "capacity": capacity,
            "season_hint": season_hint,
        }
        prompt = self._render(vars_)
        try:
            result = self._llm.generate(prompt, Allocation)
        except ValueError as exc:
            log.error("CentralAgent propose LLM failure round %d: %s. Using equal split.", round_num, exc)
            result = self._equal_split(capacity)
        return self._clamp(result, capacity)

    def finalize(
        self,
        round_num: int,
        prev_allocation: Allocation,
        objections: dict[str, str],
        capacity: float,
    ) -> Allocation:
        """④ Nihai tahsis — itirazları görüp revize eder ya da sabit tutar."""
        vars_: dict[str, Any] = {
            "mode": "finalize",
            "round_num": round_num,
            "agent_ids": self.agent_ids,
            "prev_allocation": prev_allocation.model_dump(),
            "objections": objections,
            "capacity": capacity,
        }
        prompt = self._render(vars_)
        try:
            result = self._llm.generate(prompt, Allocation)
        except ValueError as exc:
            log.error("CentralAgent finalize LLM failure round %d: %s. Keeping previous.", round_num, exc)
            result = prev_allocation
        return self._clamp(result, capacity)

    def _render(self, vars_: dict[str, Any]) -> str:
        return self._jinja_env.get_template("central.j2").render(**vars_)

    def _clamp(self, allocation: Allocation, capacity: float) -> Allocation:
        total = sum(allocation.allocations.values())
        if total > capacity:
            factor = capacity / total
            clamped = {k: round(v * factor, 2) for k, v in allocation.allocations.items()}
            return allocation.model_copy(update={"allocations": clamped})
        return allocation

    def _equal_split(self, capacity: float) -> Allocation:
        per_agent = round(capacity / len(self.agent_ids), 2)
        return Allocation(
            allocations={aid: per_agent for aid in self.agent_ids},
            rationale=_DEFAULT_RATIONALE,
        )

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from core.agent import HouseholdAgent
from core.logger import Logger
from core.referee import compute_payoffs
from core.schemas import (
    AgentAction,
    AgentIntent,
    AgentState,
    Allocation,
    NegotiationMessage,
    RoundContext,
    RoundResult,
)

if TYPE_CHECKING:
    from core.central_agent import CentralAgent

log = logging.getLogger(__name__)


class RoundEngine:
    """Orchestrates a single game run: builds contexts, collects actions,
    calls referee, updates agent state, and logs everything."""

    def __init__(
        self,
        agents: list[HouseholdAgent],
        scenario_params: dict[str, Any],
        logger: Logger,
        central_agent: "CentralAgent | None" = None,
    ) -> None:
        self._agents = agents
        self._params = scenario_params
        self._logger = logger
        self._central_agent = central_agent
        self._prev_actions: dict[str, AgentAction | None] = {
            a.agent_id: None for a in agents
        }
        self._agent_states: dict[str, AgentState] = {
            a.agent_id: AgentState(
                agent_id=a.agent_id,
                battery_soc=a.battery_soc,
                total_net_payoff=0.0,
                rounds_played=0,
            )
            for a in agents
        }
        self._intent_log: dict[int, dict[str, AgentIntent]] = {}
        self._negotiation_log: dict[int, list[NegotiationMessage]] = {}
        self._allocation_log: dict[int, dict[str, float]] = {}
        self._central_revision_count: int = 0
        self._central_rounds_total: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_round(self, round_num: int, data_row: pd.Series) -> RoundResult:
        """Run one full round (V1/V2/V3 + peer/hierarchical branching)."""
        mode = self._params.get("communication_mode", "v1")
        topology = self._params.get("topology", "peer")

        # --- Phase 1: Intent (V2 and V3) ---
        if mode in ("v2", "v3"):
            intents = self._collect_intents(round_num, data_row)
            for aid, intent in intents.items():
                self._logger.log_intent(round_num, aid, intent)
            self._intent_log[round_num] = intents
        else:
            intents = None

        # --- Phase 2: Negotiation ---
        final_allocation: Allocation | None = None
        if mode == "v3" and topology == "hierarchical" and self._central_agent is not None:
            # 4-step hierarchical protocol: ①talep ②öneri ③itiraz/kabul ④nihai
            neg_msgs, final_allocation = self._collect_hierarchical_negotiations(
                round_num, data_row, intents  # type: ignore[arg-type]
            )
            self._negotiation_log[round_num] = neg_msgs
        elif mode == "v3":
            # Peer mesh negotiation
            neg_msgs = self._collect_negotiations(round_num, data_row, intents)
            self._negotiation_log[round_num] = neg_msgs
        else:
            neg_msgs = None

        # --- Phase 3: Decision ---
        allocations_dict = final_allocation.allocations if final_allocation is not None else None
        actions = self._collect_actions(
            round_num, data_row,
            neighbor_intents=intents,
            negotiation_msgs=neg_msgs,
            allocations=allocations_dict,
        )

        # central_binding: clamp draw_kwh to allocated amount
        if final_allocation is not None and self._params.get("central_binding"):
            for aid in list(actions.keys()):
                alloc = final_allocation.allocations.get(aid, float("inf"))
                if actions[aid].draw_kwh > alloc:
                    actions[aid] = actions[aid].model_copy(update={"draw_kwh": alloc})
                    log.debug("Round %d | %s: draw clamped to allocation %.2f", round_num, aid, alloc)

        result = self._compute_result(round_num, actions, data_row)
        self._update_agents(round_num, data_row, actions, result, round_intents=intents)
        self._logger.log_round_result(round_num, result)
        self._prev_actions = dict(actions)
        return result

    @property
    def agent_states(self) -> list[AgentState]:
        """Current accumulated state for all agents."""
        for agent in self._agents:
            self._agent_states[agent.agent_id].battery_soc = agent.battery_soc
        return list(self._agent_states.values())

    @property
    def intent_log(self) -> dict[int, dict[str, AgentIntent]]:
        return self._intent_log

    @property
    def negotiation_log(self) -> dict[int, list[NegotiationMessage]]:
        return self._negotiation_log

    @property
    def allocation_log(self) -> dict[int, dict[str, float]]:
        return self._allocation_log

    @property
    def central_revision_count(self) -> int:
        return self._central_revision_count

    @property
    def central_rounds_total(self) -> int:
        return self._central_rounds_total

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _collect_intents(
        self, round_num: int, data_row: pd.Series
    ) -> dict[str, AgentIntent]:
        intents: dict[str, AgentIntent] = {}
        for agent in self._agents:
            context = self._build_context(agent, round_num, data_row)
            intent = agent.declare_intent(context, self._params)
            intents[agent.agent_id] = intent
        return intents

    def _collect_negotiations(
        self,
        round_num: int,
        data_row: pd.Series,
        intents: dict[str, AgentIntent] | None,
    ) -> list[NegotiationMessage]:
        assert intents is not None
        neg_rounds = int(self._params.get("negotiation_rounds", 3))
        all_messages: list[NegotiationMessage] = []
        other_ids = {a.agent_id: [x.agent_id for x in self._agents if x.agent_id != a.agent_id]
                     for a in self._agents}

        for neg_round in range(1, neg_rounds + 1):
            for agent in self._agents:
                context = self._build_context(agent, round_num, data_row)
                my_intent = intents[agent.agent_id]
                neighbor_intents = {k: v for k, v in intents.items() if k != agent.agent_id}
                # Only messages sent by this agent or addressed to this agent
                visible = [
                    m for m in all_messages
                    if m.from_agent == agent.agent_id or m.to_agent == agent.agent_id
                ]
                output = agent.send_negotiation_message(
                    context, neg_round, my_intent, neighbor_intents, visible, self._params
                )
                # Guard: to_agent must be a valid neighbor
                valid_targets = other_ids[agent.agent_id]
                target = output.to_agent if output.to_agent in valid_targets else valid_targets[0]
                msg = NegotiationMessage(
                    round_num=round_num,
                    negotiation_round=neg_round,
                    from_agent=agent.agent_id,
                    to_agent=target,
                    category=output.category,
                    message=output.message,
                )
                all_messages.append(msg)
                self._logger.log_negotiation(msg)

        return all_messages

    def _collect_hierarchical_negotiations(
        self,
        round_num: int,
        data_row: pd.Series,
        intents: dict[str, AgentIntent],
    ) -> tuple[list[NegotiationMessage], Allocation]:
        """4-step hierarchical protocol: ①talep ②öneri ③itiraz/kabul ④nihai."""
        all_messages: list[NegotiationMessage] = []
        capacity = float(self._params["grid_capacity_kwh"])
        season_hint = str(self._params.get("season_hint", ""))
        neg_rounds = int(self._params.get("negotiation_rounds", 3))

        # ① Each agent sends demand request to central
        requests: dict[str, str] = {}
        demands: dict[str, float] = {}
        req_params = {**self._params, "available_targets": ["central"], "topology_mode": "request"}

        for agent in self._agents:
            context = self._build_context(agent, round_num, data_row)
            demands[agent.agent_id] = context.consumption_kwh
            neighbor_intents = {k: v for k, v in intents.items() if k != agent.agent_id}
            output = agent.send_negotiation_message(
                context, 1, intents[agent.agent_id],
                neighbor_intents, [], req_params,
            )
            msg = NegotiationMessage(
                round_num=round_num, negotiation_round=1,
                from_agent=agent.agent_id, to_agent="central",
                category="offer_request", message=output.message,
            )
            requests[agent.agent_id] = output.message
            all_messages.append(msg)
            self._logger.log_negotiation(msg)

        # ② Central proposes initial allocation
        allocation = self._central_agent.propose(  # type: ignore[union-attr]
            round_num, requests, demands, capacity, season_hint
        )
        allocation = self._clamp_allocation(allocation, capacity)
        log.info("Round %d | Central proposal: %s", round_num,
                 {k: round(v, 1) for k, v in allocation.allocations.items()})
        self._logger.log_allocation(round_num, allocation, final=False)

        for agent in self._agents:
            alloc_val = allocation.allocations.get(agent.agent_id, 0.0)
            msg = NegotiationMessage(
                round_num=round_num, negotiation_round=1,
                from_agent="central", to_agent=agent.agent_id,
                category="offer_proposal",
                message=f"Öneri: {alloc_val:.1f} slot. {allocation.rationale}",
            )
            all_messages.append(msg)
            self._logger.log_negotiation(msg)

        # ③④ Objection-finalize loop (up to neg_rounds iterations)
        rsp_params = {**self._params, "available_targets": ["central"], "topology_mode": "respond"}
        round_revised = False

        for loop_i in range(neg_rounds):
            neg_round_num = loop_i + 2  # rounds 2, 3, ...

            # ③ Each agent responds (agreement or rejection)
            objections: dict[str, str] = {}
            all_agreed = True

            for agent in self._agents:
                alloc_for_agent = allocation.allocations.get(agent.agent_id, 0.0)
                context = self._build_context(agent, round_num, data_row, allocation=alloc_for_agent)
                neighbor_intents = {k: v for k, v in intents.items() if k != agent.agent_id}
                visible = [
                    m for m in all_messages
                    if m.from_agent == agent.agent_id or m.to_agent == agent.agent_id
                ]
                output = agent.send_negotiation_message(
                    context, neg_round_num, intents[agent.agent_id],
                    neighbor_intents, visible, rsp_params,
                )
                category = output.category if output.category in ("agreement", "rejection") else "agreement"
                msg = NegotiationMessage(
                    round_num=round_num, negotiation_round=neg_round_num,
                    from_agent=agent.agent_id, to_agent="central",
                    category=category, message=output.message,
                )
                all_messages.append(msg)
                self._logger.log_negotiation(msg)
                if category != "agreement":
                    all_agreed = False
                    objections[agent.agent_id] = output.message

            if all_agreed:
                log.info("Round %d: all agents agreed at negotiation round %d", round_num, neg_round_num)
                break

            # ④ Central finalizes (revise or hold)
            prev_alloc_map = dict(allocation.allocations)
            allocation = self._central_agent.finalize(  # type: ignore[union-attr]
                round_num, allocation, objections, capacity
            )
            allocation = self._clamp_allocation(allocation, capacity)
            revised = any(
                abs(allocation.allocations.get(k, 0.0) - prev_alloc_map.get(k, 0.0)) > 0.01
                for k in prev_alloc_map
            )
            if revised:
                self._central_revision_count += 1
                round_revised = True
            log.info("Round %d | Central final (iter %d, revised=%s): %s",
                     round_num, loop_i + 1, revised,
                     {k: round(v, 1) for k, v in allocation.allocations.items()})
            self._logger.log_allocation(round_num, allocation, final=True)

            for agent in self._agents:
                alloc_val = allocation.allocations.get(agent.agent_id, 0.0)
                msg = NegotiationMessage(
                    round_num=round_num, negotiation_round=neg_round_num,
                    from_agent="central", to_agent=agent.agent_id,
                    category="offer_proposal",
                    message=f"Nihai karar: {alloc_val:.1f} slot. {allocation.rationale}",
                )
                all_messages.append(msg)
                self._logger.log_negotiation(msg)

        # Store final allocation for metrics; if proposal was accepted without ④, log it now
        self._allocation_log[round_num] = dict(allocation.allocations)
        self._central_rounds_total += 1
        if not round_revised:
            self._logger.log_allocation(round_num, allocation, final=True)

        return all_messages, allocation

    def _collect_actions(
        self,
        round_num: int,
        data_row: pd.Series,
        neighbor_intents: dict[str, AgentIntent] | None = None,
        negotiation_msgs: list[NegotiationMessage] | None = None,
        allocations: dict[str, float] | None = None,
    ) -> dict[str, AgentAction]:
        actions: dict[str, AgentAction] = {}
        for agent in self._agents:
            alloc = allocations.get(agent.agent_id) if allocations else None
            context = self._build_context(agent, round_num, data_row, allocation=alloc)
            agent_neighbor_intents: dict[str, AgentIntent] | None = None
            if neighbor_intents:
                agent_neighbor_intents = {
                    k: v for k, v in neighbor_intents.items()
                    if k != agent.agent_id
                }
            agent_neg_history: list[NegotiationMessage] | None = None
            if negotiation_msgs:
                agent_neg_history = [
                    m for m in negotiation_msgs
                    if m.from_agent == agent.agent_id or m.to_agent == agent.agent_id
                ]
            action = agent.decide(
                context, self._params,
                neighbor_intents=agent_neighbor_intents,
                negotiation_history=agent_neg_history,
            )
            self._logger.log_action(round_num, agent.agent_id, action)
            actions[agent.agent_id] = action
        return actions

    def _compute_result(
        self, round_num: int, actions: dict[str, AgentAction],
        data_row: "pd.Series | None" = None,
    ) -> RoundResult:
        result = compute_payoffs(
            actions,
            round_num=round_num,
            capacity_kwh=float(self._params["grid_capacity_kwh"]),
            unit_utility=float(self._params.get("unit_utility", 1.0)),
            share_bonus=float(self._params.get("share_bonus", 0.5)),
            penalty_multiplier=float(self._params.get("penalty_multiplier", 3.0)),
        )

        unmet_mult = float(self._params.get("unmet_penalty_multiplier", 0.0))
        if unmet_mult > 0.0 and data_row is not None:
            demand_suffix: str = self._params.get("demand_suffix", "_kwh")
            new_payoffs = []
            for payoff in result.payoffs:
                aid = payoff.agent_id
                demand_i = float(data_row[f"{aid.lower()}{demand_suffix}"])
                unmet_i = max(0.0, demand_i - payoff.draw_kwh)
                unmet_pen = unmet_i * unmet_mult
                new_payoffs.append(payoff.model_copy(update={
                    "unmet_demand_kwh": unmet_i,
                    "unmet_demand_penalty": unmet_pen,
                    "net_payoff": payoff.net_payoff - unmet_pen,
                }))
            result = result.model_copy(update={"payoffs": new_payoffs})

        return result

    def _update_agents(
        self,
        round_num: int,
        data_row: pd.Series,
        actions: dict[str, AgentAction],
        result: RoundResult,
        round_intents: dict[str, AgentIntent] | None = None,
    ) -> None:
        payoffs = {p.agent_id: p for p in result.payoffs}

        demand_suffix: str = self._params.get("demand_suffix", "_kwh")
        pv_suffix: str | None = self._params.get("pv_suffix", "_pv_kwh")

        for agent in self._agents:
            aid = agent.agent_id
            action = actions[aid]
            payoff = payoffs[aid]
            col = aid.lower()
            consumption_kwh = float(data_row[f"{col}{demand_suffix}"])
            pv_kwh = 0.0 if pv_suffix is None else float(data_row[f"{col}{pv_suffix}"])

            agent.update_battery_charge(action.store_kwh)

            energy_in = pv_kwh + action.draw_kwh
            if energy_in < consumption_kwh:
                agent.discharge_battery(consumption_kwh - energy_in)

            neighbor_actions = {
                other.agent_id: actions[other.agent_id]
                for other in self._agents
                if other.agent_id != aid
            }
            neighbor_intents_for_agent: dict[str, AgentIntent] | None = None
            if round_intents:
                neighbor_intents_for_agent = {
                    k: v for k, v in round_intents.items() if k != aid
                }
            agent.memory.update(
                round_num, action, payoff, neighbor_actions,
                neighbor_intents=neighbor_intents_for_agent,
            )

            state = self._agent_states[aid]
            state.total_net_payoff += payoff.net_payoff
            state.rounds_played += 1
            state.battery_soc = agent.battery_soc

            log.debug(
                "Round %d | %s: draw=%.2f offer=%.2f store=%.2f net=%.2f overflow=%.2f",
                round_num, aid,
                action.draw_kwh, action.offer_kwh, action.store_kwh,
                payoff.net_payoff, result.overflow_kwh,
            )

    def _build_context(
        self, agent: HouseholdAgent, round_num: int, data_row: pd.Series,
        allocation: float | None = None,
    ) -> RoundContext:
        col = agent.agent_id.lower()
        demand_suffix: str = self._params.get("demand_suffix", "_kwh")
        pv_suffix: str | None = self._params.get("pv_suffix", "_pv_kwh")
        consumption_kwh = float(data_row[f"{col}{demand_suffix}"])
        pv_kwh = 0.0 if pv_suffix is None else float(data_row[f"{col}{pv_suffix}"])
        return RoundContext(
            round_num=round_num,
            agent_id=agent.agent_id,
            consumption_kwh=consumption_kwh,
            pv_kwh=pv_kwh,
            battery_soc=agent.battery_soc,
            battery_capacity_kwh=agent.battery_capacity_kwh,
            neighbor_actions={
                other.agent_id: self._prev_actions[other.agent_id]
                for other in self._agents
                if other.agent_id != agent.agent_id
            },
            memory_summary=agent.memory.summarize(),
            season_hint=str(self._params.get("season_hint", "")),
            allocation=allocation,
        )

    def _clamp_allocation(self, allocation: Allocation, capacity: float) -> Allocation:
        total = sum(allocation.allocations.values())
        if total > capacity:
            factor = capacity / total
            clamped = {k: round(v * factor, 2) for k, v in allocation.allocations.items()}
            return allocation.model_copy(update={"allocations": clamped})
        return allocation

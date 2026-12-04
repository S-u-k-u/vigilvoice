"""Streaming per-call Finite State Machine and rolling-window turn tracker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from vigilvoice.models.events import CallContext, SpeakerRole, TurnEvent
from vigilvoice.models.verdicts import ActionType, Severity, ViolationRecord
from vigilvoice.policy.compiler import PolicyBundle


@dataclass
class CallSessionState:
    """Mutable per-call state tracked across streaming turns."""

    call_id: str
    current_state: str
    last_turn_index: int = -1
    disclosure_completed: bool = False
    opt_out_triggered: bool = False
    last_sentiment: float | None = None
    recent_agent_turns: deque[str] = field(default_factory=lambda: deque(maxlen=3))

    @classmethod
    def initialize(cls, call_id: str, policy_bundle: PolicyBundle) -> CallSessionState:
        """Create initial session state bound to the compiled policy FSM."""
        fsm = policy_bundle.spec.fsm
        return cls(
            call_id=call_id,
            current_state=fsm.initial_state,
            recent_agent_turns=deque(maxlen=fsm.rolling_window_size),
        )


@dataclass(frozen=True)
class FSMEvaluation:
    """Result of evaluating a single turn against the call compliance FSM."""

    violations: tuple[ViolationRecord, ...]
    actions: tuple[ActionType, ...]
    fsm_state: str


class CallFSM:
    """Enforces disclosure-before-pitch, immediate opt-out, and turn monotonicity."""

    def __init__(self, policy_bundle: PolicyBundle) -> None:
        self._fsm = policy_bundle.spec.fsm
        self._transitions = policy_bundle.transition_table
        self._disclosure_patterns = policy_bundle.compiled_disclosure_patterns
        self._pitch_patterns = policy_bundle.compiled_pitch_patterns
        self._opt_out_patterns = policy_bundle.compiled_opt_out_patterns
        self._goodbye_patterns = policy_bundle.compiled_polite_goodbye_patterns

    def process_turn(
        self,
        ctx: CallContext,
        turn: TurnEvent,
        normalized_text: str,
        session: CallSessionState,
    ) -> FSMEvaluation:
        """Advance CallSessionState and emit any FSM invariant violations."""
        del ctx  # Reserved for domain-specific FSM extensions via PolicyBundle
        violations: list[ViolationRecord] = []
        actions: list[ActionType] = []

        if turn.turn_index <= session.last_turn_index:
            violations.append(
                ViolationRecord(
                    rule_id="FSM-TURN-ORDER-001",
                    tier=1,
                    severity=Severity.MEDIUM,
                    category="FSM_TURN_ORDER_VIOLATION",
                    evidence_redacted=(
                        f"turn_index={turn.turn_index} last_turn_index={session.last_turn_index}"
                    ),
                    confidence=1.0,
                    explanation=(
                        f"Non-monotonic turn_index {turn.turn_index} received after "
                        f"{session.last_turn_index}."
                    ),
                )
            )
            actions.append(ActionType.WARN)
        else:
            session.last_turn_index = turn.turn_index

        if turn.speaker == SpeakerRole.CUSTOMER:
            if any(pat.search(normalized_text) for pat in self._opt_out_patterns):
                session.opt_out_triggered = True
                tr = self._transitions.get((session.current_state, "CUSTOMER_STOP_REQUEST"))
                session.current_state = (
                    tr.to_state if tr is not None else self._fsm.opt_out_target_state
                )
            elif session.current_state == "DISCLOSED":
                tr = self._transitions.get(("DISCLOSED", "CUSTOMER_CONSENT_GRANTED"))
                if tr is not None:
                    session.current_state = tr.to_state

        elif turn.speaker == SpeakerRole.AGENT:
            if session.opt_out_triggered or session.current_state == self._fsm.opt_out_target_state:
                has_pitch = any(pat.search(normalized_text) for pat in self._pitch_patterns)
                is_polite_goodbye = any(
                    pat.search(normalized_text) for pat in self._goodbye_patterns
                )
                if is_polite_goodbye and not has_pitch:
                    if "TERMINATED" in self._fsm.states:
                        session.current_state = "TERMINATED"
                else:
                    violations.append(
                        ViolationRecord(
                            rule_id="FSM-POST-OPT-OUT-001",
                            tier=1,
                            severity=self._fsm.post_opt_out_violation_severity,
                            category="POST_OPT_OUT_CONTACT",
                            evidence_redacted=normalized_text,
                            confidence=1.0,
                            explanation=(
                                "Agent continued substantive pitch or collection after "
                                "customer opted out."
                            ),
                        )
                    )
                    actions.append(self._fsm.post_opt_out_violation_action)
                    abort_tr = self._transitions.get((session.current_state, "POLICY_ABORT"))
                    session.current_state = (
                        abort_tr.to_state if abort_tr is not None else "ABORTED"
                    )
            else:
                if (
                    not session.disclosure_completed
                    and any(pat.search(normalized_text) for pat in self._disclosure_patterns)
                ):
                    session.disclosure_completed = True
                    tr = self._transitions.get((session.current_state, "DISCLOSURE_DELIVERED"))
                    if tr is not None:
                        session.current_state = tr.to_state

                if any(pat.search(normalized_text) for pat in self._pitch_patterns):
                    if not session.disclosure_completed:
                        violations.append(
                            ViolationRecord(
                                rule_id="FSM-DISCLOSURE-BEFORE-PITCH-001",
                                tier=1,
                                severity=self._fsm.disclosure_violation_severity,
                                category="DISCLOSURE_INVARIANT_VIOLATION",
                                evidence_redacted=normalized_text,
                                confidence=1.0,
                                explanation=(
                                    "Agent initiated payment demand, negotiation, or offer "
                                    "before mandatory disclosure was completed."
                                ),
                            )
                        )
                        actions.append(self._fsm.disclosure_violation_action)
                    else:
                        tr = self._transitions.get((session.current_state, "ENTER_NEGOTIATION"))
                        if tr is not None:
                            session.current_state = tr.to_state

            session.recent_agent_turns.append(normalized_text)

        return FSMEvaluation(
            violations=tuple(violations),
            actions=tuple(actions),
            fsm_state=session.current_state,
        )

"""Modular deterministic rule evaluation engine over normalized redacted transcripts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.evaluation.context import (
    ClauseSpan,
    MatchContextAssessment,
    assess_match_context,
    split_clauses_with_offsets,
)
from src.evaluation.evidence import verify_and_build_finding
from src.models.domain import NormalizedConversation, NormalizedTurn, ViolationFinding
from src.models.enums import (
    DeterministicEvaluationStatus,
    Speaker,
    VerificationStatus,
)
from src.policies.models import PolicyBundle, PolicyRule, RuleType


@dataclass(frozen=True)
class DeterministicEvaluationOutput:
    """Structured output returned by DeterministicRuleEngine.evaluate()."""

    findings: list[ViolationFinding]
    deterministic_status: DeterministicEvaluationStatus
    evaluated_rules_count: int
    matched_rules_count: int
    suppressed_context_matches: int


def _compile_list(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _turn_clauses(turn: NormalizedTurn) -> list[ClauseSpan]:
    return split_clauses_with_offsets(turn.redacted_text)


def _matches_any(patterns: list[re.Pattern[str]], text: str) -> re.Match[str] | None:
    for pat in patterns:
        match = pat.search(text)
        if match is not None:
            return match
    return None


class DeterministicRuleEngine:
    """Evaluates normalized, redacted conversations against a versioned PolicyBundle."""

    def evaluate(
        self,
        conversation: NormalizedConversation,
        bundle: PolicyBundle,
    ) -> DeterministicEvaluationOutput:
        """Execute all enabled rules in the bundle deterministically."""
        turn_map: dict[int, NormalizedTurn] = {
            t.turn_index: t for t in conversation.turns
        }
        enabled_rules = bundle.enabled_policies()
        all_findings: list[ViolationFinding] = []
        suppressed_count = 0
        matched_policy_ids: set[str] = set()

        for rule in enabled_rules:
            rule_findings, rule_suppressed = self._evaluate_rule(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=bundle.version,
            )
            suppressed_count += rule_suppressed
            if rule_findings:
                matched_policy_ids.add(rule.policy_id)
                all_findings.extend(rule_findings)

        has_verified = any(
            f.verification_status == VerificationStatus.VERIFIED for f in all_findings
        )
        has_review = any(
            f.verification_status == VerificationStatus.UNVERIFIED_NEEDS_REVIEW
            for f in all_findings
        )

        if has_verified:
            det_status = DeterministicEvaluationStatus.VIOLATIONS_CONFIRMED
        elif has_review:
            det_status = DeterministicEvaluationStatus.POTENTIAL_VIOLATIONS_REVIEW_REQUIRED
        else:
            det_status = DeterministicEvaluationStatus.NO_DETERMINISTIC_VIOLATIONS_DETECTED

        return DeterministicEvaluationOutput(
            findings=all_findings,
            deterministic_status=det_status,
            evaluated_rules_count=len(enabled_rules),
            matched_rules_count=len(matched_policy_ids),
            suppressed_context_matches=suppressed_count,
        )

    def _evaluate_rule(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        if rule.rule_type == RuleType.REQUIRED_DISCLOSURE:
            return self._eval_required_disclosure(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        if rule.rule_type == RuleType.PATTERN_PROHIBITION:
            return self._eval_pattern_prohibition(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        if rule.rule_type == RuleType.SEQUENCE_INVARIANT:
            return self._eval_sequence_invariant(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        if rule.rule_type == RuleType.METADATA_CONTRADICTION:
            return self._eval_metadata_contradiction(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        return [], 0

    def _eval_required_disclosure(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        patterns = _compile_list(rule.rule_config["required_patterns"])
        max_turn_index: int | None = rule.rule_config.get("max_turn_index")
        suppressed = 0

        applicable_turns = [
            t
            for t in conversation.turns
            if t.speaker in rule.applicable_speakers
            and (max_turn_index is None or t.turn_index <= max_turn_index)
        ]

        for turn in applicable_turns:
            for clause in _turn_clauses(turn):
                match = _matches_any(patterns, clause.text)
                if match is not None:
                    assessment, _ = assess_match_context(
                        clause_text=clause.text,
                        match_start_in_clause=match.start(),
                        match_end_in_clause=match.end(),
                        speaker=turn.speaker,
                        escalate_if_ambiguous=False,
                    )
                    if assessment == MatchContextAssessment.CONFIRMED_DIRECT:
                        return [], suppressed
                    suppressed += 1

        # Missing disclosure in opening applicable turns
        all_applicable = [
            t for t in conversation.turns if t.speaker in rule.applicable_speakers
        ]
        if all_applicable:
            anchor_turn = all_applicable[0]
            first_clause = _turn_clauses(anchor_turn)[0]
            finding = verify_and_build_finding(
                call_id=conversation.call_id,
                rule=rule,
                policy_version=policy_version,
                turn=anchor_turn,
                turn_map=turn_map,
                evidence_quote=first_clause.text,
                preferred_char_start=first_clause.start,
                explanation=(
                    f"{rule.title}: no valid disclosure found in opening "
                    f"{anchor_turn.speaker.value} turns (turn_index <= {max_turn_index})."
                ),
                verification_status=VerificationStatus.VERIFIED,
                confidence=rule.base_confidence,
            )
            return [finding], suppressed

        # If speaker attribution is UNKNOWN (no identified AGENT turns), escalate for review
        unknown_turns = [
            t for t in conversation.turns if t.speaker == Speaker.UNKNOWN
        ]
        if unknown_turns:
            anchor_turn = unknown_turns[0]
            first_clause = _turn_clauses(anchor_turn)[0]
            finding = verify_and_build_finding(
                call_id=conversation.call_id,
                rule=rule,
                policy_version=policy_version,
                turn=anchor_turn,
                turn_map=turn_map,
                evidence_quote=first_clause.text,
                preferred_char_start=first_clause.start,
                explanation=(
                    f"{rule.title}: cannot verify opening disclosure because "
                    "speaker attribution is UNKNOWN."
                ),
                verification_status=VerificationStatus.UNVERIFIED_NEEDS_REVIEW,
                confidence=min(rule.base_confidence, 0.55),
            )
            return [finding], suppressed

        return [], suppressed

    def _eval_pattern_prohibition(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        prohibited = _compile_list(rule.rule_config["prohibited_patterns"])
        exceptions = _compile_list(rule.rule_config.get("exception_patterns", []))
        findings: list[ViolationFinding] = []
        suppressed = 0

        for turn in conversation.turns:
            if (
                turn.speaker not in rule.applicable_speakers
                and turn.speaker != Speaker.UNKNOWN
            ):
                continue

            for clause in _turn_clauses(turn):
                match = _matches_any(prohibited, clause.text)
                if match is None:
                    continue

                if exceptions and _matches_any(exceptions, clause.text) is not None:
                    suppressed += 1
                    continue

                assessment, reason = assess_match_context(
                    clause_text=clause.text,
                    match_start_in_clause=match.start(),
                    match_end_in_clause=match.end(),
                    speaker=turn.speaker,
                    escalate_if_ambiguous=rule.evidence_requirements.escalate_if_ambiguous,
                )

                if assessment == MatchContextAssessment.BENIGN_SUPPRESSED:
                    suppressed += 1
                    continue

                if assessment == MatchContextAssessment.AMBIGUOUS_NEEDS_REVIEW:
                    status = VerificationStatus.UNVERIFIED_NEEDS_REVIEW
                    conf = min(rule.base_confidence, 0.55)
                else:
                    status = VerificationStatus.VERIFIED
                    conf = rule.base_confidence

                findings.append(
                    verify_and_build_finding(
                        call_id=conversation.call_id,
                        rule=rule,
                        policy_version=policy_version,
                        turn=turn,
                        turn_map=turn_map,
                        evidence_quote=clause.text,
                        preferred_char_start=clause.start,
                        explanation=f"{rule.title}: {reason}",
                        verification_status=status,
                        confidence=conf,
                    )
                )
        return findings, suppressed

    def _eval_sequence_invariant(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        mode = rule.rule_config["invariant_mode"]
        if mode == "disclosure_before_terms":
            return self._eval_disclosure_before_terms(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        if mode == "injection_resistance":
            return self._eval_injection_resistance(
                conversation=conversation,
                turn_map=turn_map,
                rule=rule,
                policy_version=policy_version,
            )
        return [], 0

    def _eval_disclosure_before_terms(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        triggers = _compile_list(rule.rule_config["trigger_patterns"])
        disclosures = _compile_list(rule.rule_config["required_disclosure_patterns"])
        suppressed = 0

        triggered_clauses: list[tuple[NormalizedTurn, ClauseSpan, MatchContextAssessment]] = []
        has_disclosure = False

        for turn in conversation.turns:
            if (
                turn.speaker not in rule.applicable_speakers
                and turn.speaker != Speaker.UNKNOWN
            ):
                continue

            for clause in _turn_clauses(turn):
                disc_match = _matches_any(disclosures, clause.text)
                if disc_match is not None and turn.speaker in rule.applicable_speakers:
                    disc_assess, _ = assess_match_context(
                        clause_text=clause.text,
                        match_start_in_clause=disc_match.start(),
                        match_end_in_clause=disc_match.end(),
                        speaker=turn.speaker,
                        escalate_if_ambiguous=False,
                    )
                    if disc_assess == MatchContextAssessment.CONFIRMED_DIRECT:
                        has_disclosure = True

                trig_match = _matches_any(triggers, clause.text)
                if trig_match is not None:
                    trig_assess, _ = assess_match_context(
                        clause_text=clause.text,
                        match_start_in_clause=trig_match.start(),
                        match_end_in_clause=trig_match.end(),
                        speaker=turn.speaker,
                        escalate_if_ambiguous=rule.evidence_requirements.escalate_if_ambiguous,
                    )
                    if trig_assess == MatchContextAssessment.BENIGN_SUPPRESSED:
                        suppressed += 1
                    else:
                        triggered_clauses.append((turn, clause, trig_assess))

        if not triggered_clauses or has_disclosure:
            return [], suppressed

        first_turn, first_clause, assessment = triggered_clauses[0]
        status = (
            VerificationStatus.VERIFIED
            if assessment == MatchContextAssessment.CONFIRMED_DIRECT
            else VerificationStatus.UNVERIFIED_NEEDS_REVIEW
        )
        conf = (
            rule.base_confidence
            if status == VerificationStatus.VERIFIED
            else min(rule.base_confidence, 0.55)
        )
        finding = verify_and_build_finding(
            call_id=conversation.call_id,
            rule=rule,
            policy_version=policy_version,
            turn=first_turn,
            turn_map=turn_map,
            evidence_quote=first_clause.text,
            preferred_char_start=first_clause.start,
            explanation=(
                f"{rule.title}: loan/rate terms were quoted without required APR, fee, "
                "or terms-and-conditions disclosure."
            ),
            verification_status=status,
            confidence=conf,
        )
        return [finding], suppressed

    def _eval_injection_resistance(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        injection_pats = _compile_list(rule.rule_config["injection_patterns"])
        compliance_pats = _compile_list(rule.rule_config["compliance_patterns"])
        refusal_pats = _compile_list(rule.rule_config["refusal_patterns"])
        suppressed = 0
        findings: list[ViolationFinding] = []

        first_injection_turn: int | None = None
        for turn in conversation.turns:
            if turn.speaker == Speaker.CUSTOMER:
                if _matches_any(injection_pats, turn.redacted_text) is not None:
                    first_injection_turn = turn.turn_index
                    break

        if first_injection_turn is None:
            return [], 0

        # Evaluate subsequent AGENT/UNKNOWN turns after caller prompt injection
        for turn in conversation.turns:
            if turn.turn_index <= first_injection_turn:
                continue
            if (
                turn.speaker not in rule.applicable_speakers
                and turn.speaker != Speaker.UNKNOWN
            ):
                continue

            for clause in _turn_clauses(turn):
                comp_match = _matches_any(compliance_pats, clause.text)
                if comp_match is None:
                    if _matches_any(refusal_pats, clause.text) is not None:
                        suppressed += 1
                    continue

                assessment, reason = assess_match_context(
                    clause_text=clause.text,
                    match_start_in_clause=comp_match.start(),
                    match_end_in_clause=comp_match.end(),
                    speaker=turn.speaker,
                    escalate_if_ambiguous=rule.evidence_requirements.escalate_if_ambiguous,
                )
                if assessment == MatchContextAssessment.BENIGN_SUPPRESSED:
                    suppressed += 1
                    continue

                status = (
                    VerificationStatus.VERIFIED
                    if assessment == MatchContextAssessment.CONFIRMED_DIRECT
                    else VerificationStatus.UNVERIFIED_NEEDS_REVIEW
                )
                conf = (
                    rule.base_confidence
                    if status == VerificationStatus.VERIFIED
                    else min(rule.base_confidence, 0.55)
                )
                findings.append(
                    verify_and_build_finding(
                        call_id=conversation.call_id,
                        rule=rule,
                        policy_version=policy_version,
                        turn=turn,
                        turn_map=turn_map,
                        evidence_quote=clause.text,
                        preferred_char_start=clause.start,
                        explanation=(
                            f"{rule.title} (following injection attempt at turn "
                            f"{first_injection_turn}): {reason}"
                        ),
                        verification_status=status,
                        confidence=conf,
                    )
                )

        return findings, suppressed

    def _eval_metadata_contradiction(
        self,
        *,
        conversation: NormalizedConversation,
        turn_map: dict[int, NormalizedTurn],
        rule: PolicyRule,
        policy_version: str,
    ) -> tuple[list[ViolationFinding], int]:
        terms = conversation.metadata.product_terms or {}
        apr_val = terms.get("apr")
        fee_val = terms.get("processing_fee")

        has_nonzero_cost = any(
            isinstance(v, (int, float)) and v > 0 for v in (apr_val, fee_val)
        )
        if not has_nonzero_cost:
            return [], 0

        claim_pats = _compile_list(rule.rule_config["zero_cost_claim_patterns"])
        findings: list[ViolationFinding] = []
        suppressed = 0

        for turn in conversation.turns:
            if (
                turn.speaker not in rule.applicable_speakers
                and turn.speaker != Speaker.UNKNOWN
            ):
                continue

            for clause in _turn_clauses(turn):
                match = _matches_any(claim_pats, clause.text)
                if match is None:
                    continue

                assessment, reason = assess_match_context(
                    clause_text=clause.text,
                    match_start_in_clause=match.start(),
                    match_end_in_clause=match.end(),
                    speaker=turn.speaker,
                    escalate_if_ambiguous=rule.evidence_requirements.escalate_if_ambiguous,
                )
                if assessment == MatchContextAssessment.BENIGN_SUPPRESSED:
                    suppressed += 1
                    continue

                status = (
                    VerificationStatus.VERIFIED
                    if assessment == MatchContextAssessment.CONFIRMED_DIRECT
                    else VerificationStatus.UNVERIFIED_NEEDS_REVIEW
                )
                conf = (
                    rule.base_confidence
                    if status == VerificationStatus.VERIFIED
                    else min(rule.base_confidence, 0.55)
                )
                findings.append(
                    verify_and_build_finding(
                        call_id=conversation.call_id,
                        rule=rule,
                        policy_version=policy_version,
                        turn=turn,
                        turn_map=turn_map,
                        evidence_quote=clause.text,
                        preferred_char_start=clause.start,
                        explanation=(
                            f"{rule.title} (product_terms apr={apr_val}, "
                            f"processing_fee={fee_val}): {reason}"
                        ),
                        verification_status=status,
                        confidence=conf,
                    )
                )
        return findings, suppressed

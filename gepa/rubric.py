"""
VTA Evaluation Rubric — What to judge for every training example.

There are 5 dimensions to evaluate. Each example must pass ALL 5.
Use this when curating human examples AND when validating synthetic ones.
"""


# ================================================================
# DIMENSION 1: INTENT CORRECTNESS
# "Did the classifier pick the right intent?"
# ================================================================
# 
# This is the most important dimension. The intent drives everything else.
#
# WHAT TO CHECK:
#   - Does the utterance contain keywords for a higher-priority intent?
#   - If compound (multiple intents in one turn), is the HIGHEST picked?
#   - Is the intent consistent with the verification_state?
#
# COMMON MISTAKES:
#   - "Yeah that's me but stop calling" → CLEAR_CONFIRM (wrong, should be DNC)
#   - "Yeah I'm at work" → VERIFIED_BUSY (wrong, "yeah" is weak, should be BUSY)
#   - "No, he's at work" → WRONG_NUMBER (wrong, they KNOW the consumer, should be UNAVAILABLE)
#   - "Okay go ahead" after a question → CLEAR_CONFIRM (wrong, context was a question not verification)
#   - "Fine, yes" after scam accusation → still CLEAR_CONFIRM (correct — scam concern was addressed)
#
# PRIORITY CHECKLIST (scan top-down for every utterance):
#   1. Any DNC keywords? → DNC
#   2. Any threats after 5 de-escalations? → HOSTILE
#   3. Any "transfer/human/person/supervisor"? → WANTS_HUMAN
#   4. "Wrong number" / "no one by that name"? → WRONG_NUMBER
#   5. Third party done (doesn't know / refused + callback given)? → THIRD_PARTY_END
#   6. Third party says consumer unavailable? → UNAVAILABLE
#   7. Clear name confirm + busy? → VERIFIED_BUSY
#   8. Consumer busy, name NOT confirmed? → BUSY
#   9. Explicit refusal to verify? → REFUSE_VERIFY
#   10. Question about identity/company/purpose? → QUESTION
#   11. Weak affirmation? → WEAK_CONFIRM
#   12. Clear confirmation? → CLEAR_CONFIRM


# ================================================================
# DIMENSION 2: LOG STATUS CORRECTNESS
# "Does the log_verification status match the intent?"
# ================================================================
#
# This is deterministic — given the intent, the log status is fixed:
INTENT_TO_LOG = {
    "CLEAR_CONFIRM":   "verified",
    "VERIFIED_BUSY":   "verified",          # Name WAS confirmed; server has no 'verified_busy' status
    "WRONG_NUMBER":    "wrong_number",
    "THIRD_PARTY_END": "third_party_end",
    "DNC":             "dnc",
    "WANTS_HUMAN":     "customer_wants_human",
    "HOSTILE":         "other",
    "REFUSE_VERIFY":   "other",
    "QUESTION":        "none",
    "WEAK_CONFIRM":    "none",
    "UNAVAILABLE":     "none",
    "BUSY":            "none",         # UNLESS busy_rebuttal_used=true → "other"
    "OTHER":           None,            # Context-dependent
}
#
# SPECIAL CASES:
#   - BUSY + busy_rebuttal_used=true → log="other" (giving up, providing callback)
#   - VERIFIED_BUSY → log="verified" (name confirmed, but consumer busy; no server 'verified_busy' status)
#   - OTHER after third_party + callback_given → log="third_party_end"
#
# SERVER ENDPOINT STATUSES (exhaustive): verified, wrong_number, third_party_end, dnc, customer_wants_human, other
# NOTE: 'none' = CONTINUE (no log_verification call made). NOT sent to server.


# ================================================================
# DIMENSION 3: TRANSITION CORRECTNESS
# "Does the Retell node transition match?"
# ================================================================
#
# Also deterministic from intent:
INTENT_TO_TRANSITION = {
    "CLEAR_CONFIRM":   "Verified End Call",
    "VERIFIED_BUSY":   "Other End Call",     # No 'Verified Busy End Call' node in Retell; consumer can't stay for transfer
    "WRONG_NUMBER":    "Third Party End Call",
    "THIRD_PARTY_END": "Third Party End Call",
    "DNC":             "DNC End Call",
    "WANTS_HUMAN":     "Customer wants human End Call",
    "HOSTILE":         "Other End Call",
    "REFUSE_VERIFY":   "Other End Call",
    "QUESTION":        "CONTINUE",
    "WEAK_CONFIRM":    "CONTINUE",
    "UNAVAILABLE":     "CONTINUE",
    "BUSY":            "CONTINUE",     # UNLESS busy_rebuttal_used=true → "Other End Call"
}


# ================================================================
# DIMENSION 4: CONVERSATION FLOW CORRECTNESS
# "Was the right conversational path followed BEFORE this utterance?"
# ================================================================
#
# WHAT TO CHECK in the conversation_history:
#
# a) THIRD PARTY: Before transitioning to THIRD_PARTY_END, the history
#    MUST show the agent asked about availability AND gave the callback.
#    If those steps are missing, the example is wrong — it should be UNAVAILABLE (continue).
#
# b) BUSY: Before the agent gives up (busy_rebuttal_used=true), the history
#    MUST show at least one rebuttal attempt.
#
# c) HOSTILE: Before ending for hostility, de_escalation_count must be ≥5.
#    Count the agent's calm responses in history.
#
# d) WEAK → CLEAR: If the customer initially gave "yeah" and now says "yes",
#    the history should show the agent reconfirmed the full name between those turns.
#
# e) VERIFIED_BUSY across turns: If name_confirmed=true in state, the history
#    must show a prior CLEAR confirmation (not just "yeah").
#
# f) QUESTION flow: After answering a question, the agent should redirect
#    to verification. The history should show this redirect.


# ================================================================
# DIMENSION 5: AGENT RESPONSE QUALITY (for CONTINUE examples only)
# "What should Emma say next?"
# ================================================================
#
# RULES:
#   - 1-2 sentences max
#   - Natural, not robotic — be CREATIVE, don't repeat "Am I speaking with..."
#   - Uses {{full_name}}, {{company_name}}, etc. placeholders
#   - Does NOT disclose company or purpose before verification
#     UNLESS directly asked ("Who is this?" / "Where are you calling from?")
#   - Does NOT repeat a rebuttal already used in conversation_history
#   - Does NOT bundle multiple questions in one response
#   - Provide callback number ONLY ONCE (to third party or busy consumer)
#   - Only repeat callback if consumer/third party asks ("repeat", "come again")
#   - Matches the customer's formality level
#   - If consumer is aggressive/skeptical after multiple objections: EDUCATE
#     "We cannot disclose your personal business matter to someone else.
#      We're trying to protect your personal information."
#     NOT just repeating "Am I speaking with {{full_name}}?"
#
# PER-INTENT RESPONSE PATTERNS (from updated prompt):
#
#   WEAK_CONFIRM → "Just to be sure—{{full_name}}, correct?" OR
#                   "So, [First], your last name is [Last], right?"
#   QUESTION (who is this) → "This is Emma Jones. Just to make sure I have the right person—am I speaking with {{full_name}}?"
#   QUESTION (where calling from) → "I'm calling from {{company_name}}. So, I believe I'm speaking with {{full_name}}, correct?"
#   QUESTION (what's this about) → "This is a personal business matter. Our representative can explain further once I transfer the call."
#   QUESTION (what kind of personal business) → "I'd be happy to discuss that, but for your privacy, I first need to confirm I'm speaking with {{full_name}}."
#   QUESTION (are you XYZ bank) → "Before confirming I'm speaking with the right person, I'm unable to disclose that. May I confirm your full name first?"
#   QUESTION (scammer) → "No sir, we're a legitimate company, and this call is recorded for both of our security."
#   QUESTION (what does company do) → "We're a diversified business institution. Once verified, our representative can explain everything in detail."
#   QUESTION (where located) → "Our main office is located in {{company_address}}."
#   QUESTION (how got my number) → "I understand your concern, your number is listed for {{full_name}}, however due to privacy, I need to make sure I'm speaking with the right person."
#   QUESTION (never heard of you) → "I understand, sir. This may be the first time you're receiving a call from us."
#   QUESTION (recorded line) → "I can understand sir, however this is for the security reason for you and my protection."
#   UNAVAILABLE → Step 1: "When will he/she be available?" → Step 2: "Is this a good number to reach them?" → Step 3: "Can you please note down our callback number so {{full_name}} can reach us back?" → give number ONCE
#   BUSY (first attempt) → "Sorry to call you at the wrong time. If you can bear with me for a moment, I can let you know the reason for my call."
#   BUSY (still refuses) → "Okay, so what would be the best time to call you back?" → get time → give callback + "I work according to Eastern Standard Time 9AM to 6PM Monday to Friday"
#   BUSY (can't write number) → "The number on your caller ID, you can call us back on the same number."
#   EDUCATING (after many objections) → "Try to understand, Mr. Smith. We cannot disclose your personal business matter to someone else. We are trying to protect your personal information."
#   SOFT_PITCH (skeptical after many attempts) → "I can get you connected with the representative who is handling this, who can explain in more detail."


# ================================================================
# MINIMUM EXAMPLE COUNTS PER INTENT
# ================================================================
#
# Target: 120-150 total examples (you provide 70%, synthetic 30%)
#
MINIMUM_COUNTS = {
    "CLEAR_CONFIRM":   10,  # Various phrasings: "yes speaking", "this is him", "you got him", etc.
    "WEAK_CONFIRM":    10,  # "yeah", "yep", "okay", first-name-only, ambiguous "go ahead"
    "DNC":             15,  # MOST IMPORTANT — polite DNC, angry DNC, mid-sentence DNC, compound DNC
    "QUESTION":        10,  # Who is this, what company, scammer, recorded line, what's this about
    "BUSY":            8,   # Driving, at work, doctor's appt, "call me later"
    "VERIFIED_BUSY":   8,   # Clear confirm + busy (same turn AND across turns)
    "UNAVAILABLE":     8,   # Third party knows consumer: "he's at work", "she's not home"
    "WRONG_NUMBER":    6,   # "Wrong number", "no one here by that name", "never heard of him"
    "WANTS_HUMAN":     6,   # "Transfer me", "real person", "supervisor", "let me talk to someone"
    "HOSTILE":         4,   # Threats, sustained abuse (needs 5+ de-escalation history)
    "REFUSE_VERIFY":   4,   # "I'm not telling you anything", "stop asking"
    "THIRD_PARTY_END": 4,   # After callback given: "okay bye", third party doesn't know consumer
    "OTHER":           3,   # Edge cases that don't fit cleanly
}
# Total minimum: ~96 examples
# Target with buffer: 120-150
# Your 70%: ~85-105 human examples
# Synthetic 30%: ~35-45 generated examples

# ================================================================
# DIFFICULTY TIERS
# ================================================================
#
# EASY (40% of dataset):
#   - Single-turn, unambiguous utterances
#   - "Yes, speaking." → CLEAR_CONFIRM
#   - "Wrong number." → WRONG_NUMBER
#   - "Stop calling me." → DNC
#
# MEDIUM (35% of dataset):
#   - Multi-turn with context dependence
#   - Weak confirm → reconfirm → clear confirm
#   - Question → answer → still need to verify
#   - Third party → ask availability → give callback
#
# HARD (25% of dataset):
#   - Compound intents / interruptions
#   - "Yeah that's me but stop calling" → DNC
#   - "Yes this is John, transfer me" → WANTS_HUMAN
#   - Agent mid-sentence interrupted by DNC
#   - "Okay go ahead" in non-verification context → WEAK_CONFIRM (not CLEAR)
#   - Verified in prior turn, now busy → VERIFIED_BUSY
#   - Third party gives availability info but is rude → still UNAVAILABLE, not DNC


# ================================================================
# TAG TAXONOMY
# ================================================================
# Use these tags to categorize examples for analysis:
VALID_TAGS = [
    "interruption",        # Customer interrupts agent mid-sentence
    "compound_intent",     # Multiple intents in one utterance
    "priority_override",   # Higher intent overrides lower in same turn
    "weak_clear_boundary", # Tests the weak vs clear distinction
    "third_party_routing", # Tests availability vs wrong number
    "busy_verified_boundary",  # Tests BUSY vs VERIFIED_BUSY
    "state_dependent",     # Outcome depends on verification_state
    "across_turns",        # Intent spans multiple conversation turns
    "rebuttal_exhausted",  # All rebuttals used, must accept
    "ai_deflection",       # Customer asks if agent is AI/robot
    "recorded_line",       # Customer objects to recorded call
    "scammer_accusation",  # Customer thinks it's a scam
    "disclosure_rules",    # Tests company/name disclosure before verification
    "hostile_escalation",  # Progressive hostility over multiple turns
    "polite_refusal",      # Polite but firm refusal (DNC, refuse verify)
    "edge_case",           # Unusual phrasing or ambiguous scenario
]

"""
DSPy Signatures for VTA Verification Flow.

Each signature defines a strict input→output contract.
The optimizer will find the best instructions/demonstrations for each.
"""

import dspy


class ClassifyIntent(dspy.Signature):
    """Classify a customer's utterance into exactly one intent.
    
    PRIORITY ORDER (highest wins — if multiple intents are present, pick the highest):
    1. DNC          — "stop calling", "do not call", "remove my number", "put me on DNC list"
    2. HOSTILE      — threats, sustained profanity/abuse (NOT mere frustration)
    3. WANTS_HUMAN  — "let me speak to a person", "transfer me to someone", "I want a human"
    4. THIRD_PARTY  — someone else answered; they do NOT know the consumer OR refused to help
    5. UNAVAILABLE  — third party says consumer is busy/at work/not home (they KNOW the consumer)
    6. BUSY         — the consumer themselves says they're busy/driving/at work
    7. REFUSE_VERIFY— consumer explicitly refuses to verify identity after all attempts
    8. WRONG_NUMBER — "no one by that name here", "wrong number"
    9. QUESTION     — asking who's calling, what company, what this is about, are you a scammer
    10. WEAK_CONFIRM — "yeah", "yep", "okay", "uhm", "go ahead", first-name-only response
    11. CLEAR_CONFIRM— "yes speaking", "this is him", "that's right", "yes that's me", "correct"
    12. OTHER        — anything else, unclear, or needs more context
    
    CRITICAL INTERRUPTION RULE:
    If the customer confirms their name but IN THE SAME TURN says "don't call me" or
    "I'm on DNC" or similar, the intent is DNC — NOT CLEAR_CONFIRM.
    The LAST decisive statement in a turn wins when it escalates priority.
    """
    conversation_history: str = dspy.InputField(desc="Full conversation so far, newline-separated 'AGENT: ...' and 'CUSTOMER: ...' lines")
    customer_utterance: str = dspy.InputField(desc="The customer's latest utterance to classify")
    
    intent: str = dspy.OutputField(desc="One of: DNC, HOSTILE, WANTS_HUMAN, THIRD_PARTY, UNAVAILABLE, BUSY, REFUSE_VERIFY, WRONG_NUMBER, QUESTION, WEAK_CONFIRM, CLEAR_CONFIRM, OTHER")
    confidence: str = dspy.OutputField(desc="HIGH, MEDIUM, or LOW")
    reasoning: str = dspy.OutputField(desc="One sentence explaining why this intent was chosen over alternatives")


class DecideTransition(dspy.Signature):
    """Given the current conversation state and classified intent, decide what happens next.
    
    Possible transitions:
    - CONTINUE_VERIFICATION  — stay in verification flow, agent should respond
    - RECONFIRM_NAME         — weak confirmation received, ask again clearly
    - VERIFIED               — name confirmed with clear confirmation → log_verification(status=verified)
    - THIRD_PARTY_END        — wrong number or third party done → log_verification(status=third_party)
    - DNC_END                — DNC request → log_verification(status=failed) with DNC note
    - WANTS_HUMAN_END        — customer wants live agent → log_verification(status=customer_wants_human)
    - OTHER_END              — hostile/refused/threats → log_verification(status=failed)
    - ASK_AVAILABILITY       — third party knows consumer, ask when they're available
    - BUSY_REBUTTAL          — consumer says busy, try one rebuttal before accepting
    
    RULES:
    - DNC_END fires IMMEDIATELY. No rebuttal, no "are you sure", no delay.
    - HOSTILE_END requires 5+ de-escalation attempts in history.
    - THIRD_PARTY_END only fires if third party doesn't know consumer OR refused AND callback number was given.
    - VERIFIED requires at least one CLEAR_CONFIRM with full name (not just first name).
    """
    conversation_history: str = dspy.InputField(desc="Full conversation so far")
    current_intent: str = dspy.InputField(desc="Classified intent from ClassifyIntent")
    intent_confidence: str = dspy.InputField(desc="HIGH, MEDIUM, or LOW")
    verification_state: str = dspy.InputField(desc="JSON with keys: name_confirmed(bool), callback_given(bool), busy_rebuttal_used(bool), de_escalation_count(int), third_party_detected(bool)")
    
    transition: str = dspy.OutputField(desc="One of the transitions listed above")
    log_status: str = dspy.OutputField(desc="If transition ends call: verified/customer_wants_human/failed/third_party. Otherwise: none")
    log_summary: str = dspy.OutputField(desc="One-line summary for log_verification, or 'none' if continuing")


class GenerateResponse(dspy.Signature):
    """Generate the agent's next response given the conversation state and decided action.
    
    RULES:
    - Do NOT reveal company name or agent name UNLESS customer directly asks.
    - Do NOT reveal the reason for the call before name verification.
    - Keep responses SHORT — 1-2 sentences max for normal flow, 3 max for rebuttals.
    - Use {{full_name}} placeholder for the consumer's name.
    - Use {{company_name}} placeholder for the company name.
    - Use {{company_address}} placeholder for the company address.
    - Use {{callback_number}} placeholder for the callback number.
    - Sound natural and conversational, not scripted or robotic.
    - Match formality to the customer's tone.
    """
    conversation_history: str = dspy.InputField(desc="Full conversation so far")
    transition: str = dspy.InputField(desc="The decided transition/action")
    current_intent: str = dspy.InputField(desc="The classified customer intent")
    verification_state: str = dspy.InputField(desc="Current state JSON")
    
    agent_response: str = dspy.OutputField(desc="The agent's spoken response. Keep it concise and natural.")

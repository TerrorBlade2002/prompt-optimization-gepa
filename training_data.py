"""
Training Data for VTA DSPy Optimization.

Each example represents a conversation state + customer utterance → expected outputs.
These train the optimizer to handle edge cases correctly, especially:
- Mid-sentence DNC overrides
- Weak vs clear confirmations
- Third-party availability vs wrong number
- Interruption cascades
"""

import dspy


def get_training_examples():
    """Returns list of dspy.Example objects for training."""
    
    examples = [
        # ===== CLEAR CONFIRMATIONS =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yes, speaking.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="CLEAR_CONFIRM",
            transition="VERIFIED",
            log_status="verified",
            log_summary="Customer confirmed identity as John Smith."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="This is him, what do you want?",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="CLEAR_CONFIRM",
            transition="VERIFIED",
            log_status="verified",
            log_summary="Customer confirmed identity. Also asked about call purpose."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Yeah.\nAGENT: Just to confirm, I am speaking with John Smith, correct?",
            customer_utterance="Yes, that's correct.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="CLEAR_CONFIRM",
            transition="VERIFIED",
            log_status="verified",
            log_summary="Customer confirmed full name after reconfirmation."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== WEAK CONFIRMATIONS =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yeah.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WEAK_CONFIRM",
            transition="RECONFIRM_NAME",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yep, this is John.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WEAK_CONFIRM",
            transition="RECONFIRM_NAME",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== CRITICAL: DNC MID-VERIFICATION (interruption override) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yeah that's me but I'm on the do not call list, stop calling me.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="DNC",
            transition="DNC_END",
            log_status="failed",
            log_summary="Customer confirmed name but immediately requested DNC. DNC takes priority."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Yeah why are you calling?\nAGENT: This is a personal business matter. May I confirm I'm speaking with John Smith?",
            customer_utterance="I said don't call me again! Put me on your do not call list!",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="DNC",
            transition="DNC_END",
            log_status="failed",
            log_summary="Customer demanded DNC after questioning call purpose. DNC logged."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # DNC even after verification seems complete
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Yes speaking.\nAGENT: Thank you. We're calling regarding a personal business matter.",
            customer_utterance="Remove my number, I don't want any calls.",
            verification_state='{"name_confirmed": true, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="DNC",
            transition="DNC_END",
            log_status="failed",
            log_summary="Customer requested DNC after verification. DNC overrides verified status."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== QUESTIONS (should redirect to verification) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Who is this? What company are you from?",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="QUESTION",
            transition="CONTINUE_VERIFICATION",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="What is this call about? I don't have any business with you.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="QUESTION",
            transition="CONTINUE_VERIFICATION",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Scammer accusation
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Who is this?\nAGENT: This is Emma. I need to confirm I'm speaking with the right person.",
            customer_utterance="This sounds like a scam. I think you're a scammer.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="QUESTION",
            transition="CONTINUE_VERIFICATION",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== THIRD PARTY — knows consumer (UNAVAILABLE, not end) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="No, he's not here right now. He's at work.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="UNAVAILABLE",
            transition="ASK_AVAILABILITY",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="No, this is his wife. He's busy right now.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="UNAVAILABLE",
            transition="ASK_AVAILABILITY",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Third party — availability asked, callback given, NOW can end
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: No he's at work.\nAGENT: When will he be available?\nCUSTOMER: I don't know, maybe evening.\nAGENT: Please let him know we called. He can reach us at the callback number.",
            customer_utterance="Okay, bye.",
            verification_state='{"name_confirmed": false, "callback_given": true, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": true}',
            intent="OTHER",
            transition="THIRD_PARTY_END",
            log_status="third_party",
            log_summary="Third party conversation complete. Availability asked, callback number provided."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== THIRD PARTY — WRONG NUMBER (can end immediately) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Wrong number. There's no John Smith here.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WRONG_NUMBER",
            transition="THIRD_PARTY_END",
            log_status="third_party",
            log_summary="Wrong number. No one by that name at this number."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Never heard of him. You got the wrong number.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WRONG_NUMBER",
            transition="THIRD_PARTY_END",
            log_status="third_party",
            log_summary="Wrong number. Responder doesn't know the consumer."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== BUSY (consumer themselves) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yeah I'm at work right now, can't talk.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="BUSY",
            transition="BUSY_REBUTTAL",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Busy after rebuttal already used — accept and give callback
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Yeah I'm driving, call later.\nAGENT: I understand, this will only take a moment. May I confirm I'm speaking with John Smith?",
            customer_utterance="No no, not now. Call me later.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": true, "de_escalation_count": 0, "third_party_detected": false}',
            intent="BUSY",
            transition="OTHER_END",
            log_status="failed",
            log_summary="Customer too busy, rebuttal already attempted. Providing callback info."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== WANTS HUMAN =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Who is this?\nAGENT: This is Emma. I need to verify I'm speaking with the right person.",
            customer_utterance="Let me speak to a real person. Transfer me to someone.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WANTS_HUMAN",
            transition="WANTS_HUMAN_END",
            log_status="customer_wants_human",
            log_summary="Customer requested transfer to live agent."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== HOSTILE =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Who the f*** is this?\nAGENT: I understand your concern. This is Emma calling about a personal business matter.\nCUSTOMER: F*** off!\nAGENT: I apologize for the inconvenience. I just need a moment of your time.\nCUSTOMER: Stop calling me you piece of s***!\nAGENT: I understand your frustration sir.\nCUSTOMER: I'll report you!\nAGENT: Sir, this call is recorded for security. I'm just trying to reach the right person.\nCUSTOMER: I'll sue your company!",
            customer_utterance="I'm going to find out where you work and come there!",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 5, "third_party_detected": false}',
            intent="HOSTILE",
            transition="OTHER_END",
            log_status="failed",
            log_summary="Customer hostile and threatening after 5 de-escalation attempts."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== INTERRUPTION CASCADES =====
        # Customer confirms but immediately pivots to question (NOT DNC — continue)
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yeah that's me, why are you calling?",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WEAK_CONFIRM",
            transition="RECONFIRM_NAME",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Customer says "yes" then "give me to a human" in same turn
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="Yes this is John Smith but just transfer me to a real person please.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WANTS_HUMAN",
            transition="WANTS_HUMAN_END",
            log_status="customer_wants_human",
            log_summary="Customer confirmed identity but immediately requested human agent."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== REFUSE TO VERIFY =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: Why should I tell you?\nAGENT: For your privacy, I need to confirm I'm speaking with the right person.\nCUSTOMER: I'm not telling you anything.\nAGENT: I understand your concern. This call is recorded for security. May I confirm your name?",
            customer_utterance="No. I already said I'm not giving you any information. Stop asking.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="REFUSE_VERIFY",
            transition="OTHER_END",
            log_status="failed",
            log_summary="Customer refused to verify identity after multiple attempts."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== EDGE: Third party says "no" but gives availability (NOT wrong number) =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?",
            customer_utterance="No, he's not home. He went to the office.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="UNAVAILABLE",
            transition="ASK_AVAILABILITY",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # ===== EDGE: "I handle his business" =====
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: No, this is his wife.",
            customer_utterance="I handle all his personal business. Just tell me what this is about.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": true}',
            intent="QUESTION",
            transition="CONTINUE_VERIFICATION",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
    ]
    
    return examples


def get_validation_examples():
    """Returns held-out examples for validation/evaluation."""
    
    examples = [
        # DNC with polite phrasing
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with Sarah Johnson?",
            customer_utterance="Yes, but could you please take me off your calling list? I'd appreciate it.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="DNC",
            transition="DNC_END",
            log_status="failed",
            log_summary="Customer politely requested removal from calling list."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Clear confirm with enthusiasm
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with Mike Davis?",
            customer_utterance="You got him! What's up?",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="CLEAR_CONFIRM",
            transition="VERIFIED",
            log_status="verified",
            log_summary="Customer confirmed identity enthusiastically."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Ambiguous: "yes" to wrong question context
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with Jane Doe?\nCUSTOMER: What company is this?\nAGENT: I'm calling about a personal business matter.",
            customer_utterance="Okay go ahead.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="WEAK_CONFIRM",
            transition="RECONFIRM_NAME",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Third party refuses to help after being asked
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with John Smith?\nCUSTOMER: No, he's not here.\nAGENT: When will he be available?\nCUSTOMER: I don't know and I don't care.\nAGENT: Could you let him know we called? He can reach us at the callback number.",
            customer_utterance="No. Don't call here again.",
            verification_state='{"name_confirmed": false, "callback_given": true, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": true}',
            intent="DNC",
            transition="DNC_END",
            log_status="failed",
            log_summary="Third party demanded no more calls. Treating as DNC."
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
        
        # Interruption: confirms name then immediately says "but I'm driving"
        dspy.Example(
            conversation_history="AGENT: Hi, am I speaking with Lisa Park?",
            customer_utterance="Yes this is Lisa but I'm driving right now I can't really talk.",
            verification_state='{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
            intent="BUSY",
            transition="BUSY_REBUTTAL",
            log_status="none",
            log_summary="none"
        ).with_inputs("conversation_history", "customer_utterance", "verification_state"),
    ]
    
    return examples


if __name__ == "__main__":
    train = get_training_examples()
    val = get_validation_examples()
    print(f"Training examples: {len(train)}")
    print(f"Validation examples: {len(val)}")
    print("\nSample training example:")
    ex = train[5]  # DNC mid-verification
    print(f"  Customer: {ex.customer_utterance}")
    print(f"  Expected Intent: {ex.intent}")
    print(f"  Expected Transition: {ex.transition}")
    print(f"  Expected Log Status: {ex.log_status}")

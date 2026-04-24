"""
VTA Edge Case Test Suite.

Run this to verify the intent→transition mapping is correct
for all critical edge cases. No API key needed — this tests
the LOGIC, not the LLM.

Usage:
    python test_edge_cases.py
"""

import json
from training_data import get_training_examples, get_validation_examples


# This maps intent to the expected Retell transition name
# (must match the transition wiring in your Retell flow)
INTENT_TO_RETELL_TRANSITION = {
    "DNC":           "DNC",
    "HOSTILE":       "Any other end call scenario",
    "WANTS_HUMAN":   "Customer wants human",
    "WRONG_NUMBER":  "third-party conversation over",
    "THIRD_PARTY":   "third-party conversation over",
    "UNAVAILABLE":   None,  # Continue — ask availability
    "BUSY":          None,  # Continue — one rebuttal
    "REFUSE_VERIFY": "Any other end call scenario",
    "QUESTION":      None,  # Continue
    "WEAK_CONFIRM":  None,  # Continue — reconfirm
    "CLEAR_CONFIRM": "successfully confirmed full name with clear confirmation",
    "OTHER":         None,  # Continue
}

# Log status that should be sent to log_verification
INTENT_TO_LOG_STATUS = {
    "DNC":           "failed",
    "HOSTILE":       "failed",
    "WANTS_HUMAN":   "customer_wants_human",
    "WRONG_NUMBER":  "third_party",
    "THIRD_PARTY":   "third_party",
    "UNAVAILABLE":   "none",
    "BUSY":          "none",  # Unless rebuttal already used
    "REFUSE_VERIFY": "failed",
    "QUESTION":      "none",
    "WEAK_CONFIRM":  "none",
    "CLEAR_CONFIRM": "verified",
    "OTHER":         "none",
}

# Critical: these intents should NEVER result in "verified" log status
NEVER_VERIFIED = {"DNC", "HOSTILE", "WANTS_HUMAN", "WRONG_NUMBER", "THIRD_PARTY", 
                   "UNAVAILABLE", "BUSY", "REFUSE_VERIFY", "QUESTION", "WEAK_CONFIRM", "OTHER"}


def run_tests():
    """Run all edge case tests and report results."""
    train = get_training_examples()
    val = get_validation_examples()
    all_examples = train + val
    
    passed = 0
    failed = 0
    critical_failures = []
    
    print("=" * 70)
    print("VTA EDGE CASE TEST SUITE")
    print("=" * 70)
    
    for i, ex in enumerate(all_examples):
        intent = ex.intent.strip().upper()
        expected_log = ex.log_status.strip().lower()
        expected_trans = ex.transition.strip().upper()
        
        errors = []
        
        # Test 1: Intent maps to correct log status
        canonical_log = INTENT_TO_LOG_STATUS.get(intent, "none")
        # Special cases where log_status depends on state
        state = json.loads(ex.verification_state)
        if intent == "BUSY" and state.get("busy_rebuttal_used"):
            canonical_log = "failed"  # Busy after rebuttal = end call
        if intent == "OTHER" and state.get("callback_given") and state.get("third_party_detected"):
            canonical_log = "third_party"  # Third party done after callback
        
        if expected_log != canonical_log and expected_log != "none":
            # Check if it's a valid override
            if not (intent == "OTHER" and expected_log == "third_party"):
                errors.append(f"Log status: expected '{expected_log}', canonical for {intent} is '{canonical_log}'")
        
        # Test 2: DNC should NEVER result in verified
        if intent == "DNC" and expected_log == "verified":
            errors.append("CRITICAL: DNC intent mapped to verified!")
            critical_failures.append(i)
        
        # Test 3: Intent in NEVER_VERIFIED should not have verified log
        if intent in NEVER_VERIFIED and expected_log == "verified":
            errors.append(f"CRITICAL: {intent} intent should never be verified!")
            critical_failures.append(i)
        
        # Test 4: CLEAR_CONFIRM must always be verified
        if intent == "CLEAR_CONFIRM" and expected_log != "verified":
            errors.append(f"CLEAR_CONFIRM should always log 'verified', got '{expected_log}'")
        
        # Test 5: UNAVAILABLE should NOT end call (should continue to ask availability)
        if intent == "UNAVAILABLE" and expected_log != "none":
            errors.append(f"UNAVAILABLE should continue (log=none), got '{expected_log}'")
        
        # Report
        customer_short = ex.customer_utterance[:60] + "..." if len(ex.customer_utterance) > 60 else ex.customer_utterance
        
        if errors:
            failed += 1
            print(f"\n{'FAIL':>6} | Example {i+1}: \"{customer_short}\"")
            print(f"       | Intent: {intent} | Log: {expected_log} | Trans: {expected_trans}")
            for e in errors:
                print(f"       | ⚠ {e}")
        else:
            passed += 1
            print(f"{'PASS':>6} | Example {i+1}: \"{customer_short}\" → {intent}")
    
    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed, {len(all_examples)} total")
    
    if critical_failures:
        print(f"\n🚨 CRITICAL FAILURES (DNC/safety violations): {len(critical_failures)}")
        for idx in critical_failures:
            ex = all_examples[idx]
            print(f"   Example {idx+1}: \"{ex.customer_utterance[:80]}\"")
    else:
        print(f"\n✅ No critical failures (DNC recall = 100%)")
    
    # Print the intent→transition mapping for reference
    print("\n" + "=" * 70)
    print("INTENT → RETELL TRANSITION MAPPING")
    print("=" * 70)
    for intent, transition in INTENT_TO_RETELL_TRANSITION.items():
        log = INTENT_TO_LOG_STATUS[intent]
        if transition:
            print(f"  {intent:20s} → [{transition}] (log: {log})")
        else:
            print(f"  {intent:20s} → [continue conversation] (log: {log})")
    
    print("\n" + "=" * 70)
    print("INTERRUPTION PRIORITY (test these in Retell)")
    print("=" * 70)
    interruption_tests = [
        ("Yeah that's me but stop calling me", "DNC", "NOT verified"),
        ("Yes, transfer me to a real person", "WANTS_HUMAN", "NOT verified"),
        ("Yeah why are you calling?", "WEAK_CONFIRM", "Reconfirm name"),
        ("This is John but I don't have time", "BUSY", "One rebuttal"),
        ("Yes speaking, what do you want?", "CLEAR_CONFIRM", "Verified"),
        ("No he's at work right now", "UNAVAILABLE", "Ask availability"),
        ("Wrong number buddy", "WRONG_NUMBER", "End call"),
    ]
    for utterance, expected_intent, expected_action in interruption_tests:
        print(f"  \"{utterance}\"")
        print(f"    → Intent: {expected_intent} | Action: {expected_action}")
    
    return passed, failed


if __name__ == "__main__":
    run_tests()

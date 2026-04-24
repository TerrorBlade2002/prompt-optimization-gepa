"""
VTA Synthetic Data Generator

Generates the 30% synthetic portion of your training data based on
patterns from your human-curated 70%.

Usage:
    # Generate synthetic examples using Claude/GPT
    export ANTHROPIC_API_KEY=sk-ant-...
    python generate_synthetic.py --count 45 --provider anthropic

    # Or with OpenAI
    export OPENAI_API_KEY=sk-...
    python generate_synthetic.py --count 45 --provider openai

    # Validate all examples (human + synthetic)
    python generate_synthetic.py --validate-only

Output: examples_synthetic.json (same schema as examples_human.json)
"""

import json
import os
import sys
import argparse
import random

# Schema constants
VALID_INTENTS = [
    "DNC", "HOSTILE", "WANTS_HUMAN", "WRONG_NUMBER", "THIRD_PARTY_END",
    "UNAVAILABLE", "VERIFIED_BUSY", "BUSY", "REFUSE_VERIFY", "QUESTION",
    "WEAK_CONFIRM", "CLEAR_CONFIRM", "OTHER"
]

VALID_LOG_STATUSES = [
    "verified", "wrong_number", "third_party_end",
    "dnc", "customer_wants_human", "other", "none"
]

VALID_TRANSITIONS = [
    "Verified End Call", "Third Party End Call",
    "DNC End Call", "Customer wants human End Call", "Other End Call",
    "Transfer Failed End Call", "CONTINUE"
]

VALID_TAGS = [
    "interruption", "compound_intent", "priority_override",
    "weak_clear_boundary", "third_party_routing", "busy_verified_boundary",
    "state_dependent", "across_turns", "rebuttal_exhausted",
    "ai_deflection", "recorded_line", "scammer_accusation",
    "disclosure_rules", "hostile_escalation", "polite_refusal", "edge_case"
]

INTENT_TO_LOG = {
    "CLEAR_CONFIRM": "verified", "VERIFIED_BUSY": "verified",
    "WRONG_NUMBER": "wrong_number", "THIRD_PARTY_END": "third_party_end",
    "DNC": "dnc", "WANTS_HUMAN": "customer_wants_human",
    "HOSTILE": "other", "REFUSE_VERIFY": "other",
    "QUESTION": "none", "WEAK_CONFIRM": "none",
    "UNAVAILABLE": "none", "BUSY": "none",
}

INTENT_TO_TRANSITION = {
    "CLEAR_CONFIRM": "Verified End Call", "VERIFIED_BUSY": "Other End Call",
    "WRONG_NUMBER": "Third Party End Call", "THIRD_PARTY_END": "Third Party End Call",
    "DNC": "DNC End Call", "WANTS_HUMAN": "Customer wants human End Call",
    "HOSTILE": "Other End Call", "REFUSE_VERIFY": "Other End Call",
    "QUESTION": "CONTINUE", "WEAK_CONFIRM": "CONTINUE",
    "UNAVAILABLE": "CONTINUE", "BUSY": "CONTINUE",
}


# ================================================================
# GENERATION PROMPT — sent to the LLM
# ================================================================

GENERATION_SYSTEM_PROMPT = """You are a training data generator for a voice AI verification agent named Emma.
Emma calls customers to verify their identity on outbound debt collection calls.

You generate realistic training examples in STRICT JSON format.
Each example simulates a real phone conversation between Emma and a customer.

RULES:
- Output ONLY valid JSON array. No markdown, no backticks, no explanation.
- Every example must follow the exact schema provided.
- Vary the customer names, phrasings, accents, moods, and scenarios.
- Include realistic speech patterns: hesitations, interruptions, slang, broken sentences.
- Multi-turn examples should show natural conversation flow with realistic agent responses.
- The INTENT must follow the priority ordering strictly.
- Compound intents (DNC + confirm, wants_human + confirm) must resolve to the HIGHER priority.

VERIFICATION STANDARD:
- Clear confirmations: "Yes", "Yes speaking", "This is him", "It's me", "That's right", "It's correct", "You got him"
- Weak affirmations: "Yeah", "Okay", "Go ahead", "Yep", "Uhm" — ALWAYS weak, must reconfirm full name
- A single clear "Yes" IS sufficient for verification.

KEY RULES:
- Third party saying "he's not here/at work/busy/not home/not available" KNOWS the consumer → UNAVAILABLE, not WRONG_NUMBER.
- VERIFIED_BUSY requires a CLEAR confirmation + busy. Weak confirm + busy = regular BUSY.
- VERIFIED_BUSY logs as "verified" (name confirmed) and transitions to "Other End Call".
- Server statuses: verified, wrong_number, third_party_end, dnc, customer_wants_human, other. NO "verified_busy".
- NO "Verified Busy End Call" node. VERIFIED_BUSY uses "Other End Call".

DISCLOSURE RULES:
- Do NOT disclose name/company before verification UNLESS consumer directly asks.
- If asked "Who is this?" → "This is Emma Jones. Am I speaking with [Consumer Full Name]?"
- If asked "Where are you calling from?" → "I'm calling from [Company Name]. Am I speaking with [Consumer Full Name]?"

REBUTTAL WORDING (use these exact patterns for expected_agent_response):
- Busy/driving: "Sorry to call you at the wrong time. If you can bear with me for a moment, I can let you know the reason for my call."
- What is this about: "This is a personal business matter. Our representative can explain further once I transfer the call."
- How got my number: "I understand your concern, your number is listed for [name], however due to privacy, I need to make sure I'm speaking with the right person."
- Scammer: "No sir, we're a legitimate company, and this call is recorded for both of our security."
- Third party callback: provide ONLY ONCE, after availability question answered. Include "I work according to Eastern Standard Time 9AM to 6PM Monday to Friday."
- Can't write number: "The number on your caller ID, you can call us back on the same number."
"""


def build_generation_prompt(intent, turn_type, difficulty, human_examples):
    """Build a prompt for generating synthetic examples of a specific type."""
    
    # Find reference examples of this intent from human data
    refs = [e for e in human_examples if e["expected_intent"] == intent]
    ref_text = ""
    for r in refs[:3]:
        ref_text += f"\nReference:\n  History: {r['conversation_history']}\n  Utterance: \"{r['customer_utterance']}\"\n  Intent: {r['expected_intent']} | Log: {r['expected_log_status']} | Trans: {r['expected_transition']}\n"
    
    state_guidance = {
        "single": 'Use state: {"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}',
        "multi": "Set state fields based on what happened in conversation_history. If name was clearly confirmed before, name_confirmed=true. If callback was given, callback_given=true. If third party detected, third_party_detected=true."
    }

    return f"""Generate 3 NEW {difficulty} {turn_type}-turn training examples for intent: {intent}

{ref_text}

{state_guidance[turn_type]}

Requirements:
- Use DIFFERENT customer names (not John Smith) — mix genders, ethnicities, formality levels
- Use DIFFERENT phrasings than the reference examples
- For {difficulty} difficulty: {"straightforward, unambiguous" if difficulty == "easy" else "context-dependent, requires reading conversation flow" if difficulty == "medium" else "compound intents, interruptions, state-dependent, or edge cases"}
- {"For multi-turn: include 2-4 AGENT/CUSTOMER exchanges before the final utterance. Show realistic back-and-forth." if turn_type == "multi" else ""}
- Include expected_agent_response for CONTINUE transitions (what Emma should say next)
- Set expected_agent_response to null for end-call transitions

Output a JSON array of 3 examples with this EXACT structure (no extra fields, no missing fields):
[
  {{
    "id": "s_{intent.lower()}_001",
    "turn_type": "{turn_type}",
    "difficulty": "{difficulty}",
    "tags": [],
    "conversation_history": "AGENT: Hi, this call is for [Name].",
    "customer_utterance": "...",
    "verification_state": {{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}},
    "expected_intent": "{intent}",
    "expected_log_status": "...",
    "expected_transition": "...",
    "expected_agent_response": "..." or null,
    "summary": "..."
  }}
]

Output ONLY the JSON array. No markdown. No backticks. No explanation."""


# ================================================================
# GENERATION
# ================================================================

def generate_synthetic(human_path, count, provider, model=None):
    """Generate synthetic examples using an LLM."""
    
    # Load human examples
    with open(human_path) as f:
        data = json.load(f)
    human_examples = data["examples"]
    print(f"Loaded {len(human_examples)} human examples\n")
    
    # Determine which intents need more examples
    human_counts = {}
    for ex in human_examples:
        intent = ex["expected_intent"]
        human_counts[intent] = human_counts.get(intent, 0) + 1
    
    # Target counts per intent for synthetic generation
    MINIMUM_COUNTS = {
        "DNC": 6, "CLEAR_CONFIRM": 4, "WEAK_CONFIRM": 4, "QUESTION": 4,
        "BUSY": 3, "VERIFIED_BUSY": 3, "UNAVAILABLE": 3, "WRONG_NUMBER": 2,
        "WANTS_HUMAN": 2, "HOSTILE": 2, "REFUSE_VERIFY": 2, "THIRD_PARTY_END": 2,
        "OTHER": 1,
    }
    
    # Build generation plan
    plan = []
    remaining = count
    for intent, target in MINIMUM_COUNTS.items():
        if remaining <= 0:
            break
        n = min(target, remaining)
        # Mix turn types and difficulties
        for i in range(n):
            turn_type = random.choice(["single", "multi"]) if intent not in {"HOSTILE", "THIRD_PARTY_END"} else "multi"
            difficulty = random.choice(["easy", "medium"]) if intent in {"CLEAR_CONFIRM", "WEAK_CONFIRM", "DNC", "WRONG_NUMBER"} else random.choice(["medium", "hard"])
            plan.append((intent, turn_type, difficulty))
            remaining -= 1
    
    print(f"Generation plan: {len(plan)} examples across {len(set(p[0] for p in plan))} intents\n")
    
    # Configure LLM
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        model_name = model or "claude-sonnet-4-20250514"
    elif provider == "openai":
        import openai
        client = openai.OpenAI()
        model_name = model or "gpt-4o-mini"
    
    # Group by intent+turn_type+difficulty to batch calls
    from collections import defaultdict
    batches = defaultdict(list)
    for intent, turn_type, difficulty in plan:
        batches[(intent, turn_type, difficulty)].append(1)
    
    all_synthetic = []
    batch_num = 0
    
    for (intent, turn_type, difficulty), items in batches.items():
        batch_num += 1
        n = len(items)
        print(f"  Batch {batch_num}: {n}x {intent} ({turn_type}, {difficulty})...", end=" ", flush=True)
        
        prompt = build_generation_prompt(intent, turn_type, difficulty, human_examples)
        
        try:
            if provider == "anthropic":
                response = client.messages.create(
                    model=model_name,
                    max_tokens=2000,
                    system=GENERATION_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}]
                )
                text = response.content[0].text
            elif provider == "openai":
                response = client.chat.completions.create(
                    model=model_name,
                    max_tokens=2000,
                    messages=[
                        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt}
                    ]
                )
                text = response.choices[0].message.content
            
            # Parse JSON
            text = text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            examples = json.loads(text)
            
            # Validate and fix IDs
            for i, ex in enumerate(examples[:n]):
                ex["id"] = f"s_{intent.lower()}_{len(all_synthetic) + i + 1:03d}"
                ex["source"] = "synthetic"
                all_synthetic.append(ex)
            
            print(f"got {min(n, len(examples))} examples")
            
        except Exception as e:
            print(f"ERROR: {e}")
            continue
    
    # Save
    output = {
        "metadata": {
            "source": "synthetic",
            "generator": f"{provider}/{model_name}",
            "count": len(all_synthetic),
        },
        "examples": all_synthetic
    }
    
    output_path = human_path.replace("human", "synthetic")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\nGenerated {len(all_synthetic)} synthetic examples → {output_path}")
    return all_synthetic


# ================================================================
# VALIDATION
# ================================================================

def validate_examples(paths):
    """Validate all examples across one or more JSON files."""
    
    all_examples = []
    for path in paths:
        if not os.path.exists(path):
            print(f"  SKIP: {path} not found")
            continue
        with open(path) as f:
            data = json.load(f)
        examples = data["examples"]
        print(f"  Loaded {len(examples)} from {path}")
        all_examples.extend(examples)
    
    print(f"\nValidating {len(all_examples)} total examples...\n")
    
    errors = []
    warnings = []
    
    # Track IDs for duplicates
    seen_ids = set()
    seen_utterances = set()
    
    # Track intent distribution
    intent_counts = {}
    difficulty_counts = {"easy": 0, "medium": 0, "hard": 0}
    turn_counts = {"single": 0, "multi": 0}
    
    for i, ex in enumerate(all_examples):
        prefix = f"[{ex.get('id', f'#{i}')}]"
        
        # --- Required fields ---
        required = ["id", "turn_type", "difficulty", "conversation_history", 
                     "customer_utterance", "verification_state", "expected_intent",
                     "expected_log_status", "expected_transition", "summary"]
        for field in required:
            if field not in ex:
                errors.append(f"{prefix} Missing required field: {field}")
        
        # --- ID uniqueness ---
        eid = ex.get("id", "")
        if eid in seen_ids:
            errors.append(f"{prefix} Duplicate ID: {eid}")
        seen_ids.add(eid)
        
        # --- Utterance uniqueness ---
        utt = ex.get("customer_utterance", "")
        if utt in seen_utterances:
            warnings.append(f"{prefix} Duplicate utterance: \"{utt[:60]}\"")
        seen_utterances.add(utt)
        
        # --- Valid enum values ---
        intent = ex.get("expected_intent", "")
        if intent not in VALID_INTENTS:
            errors.append(f"{prefix} Invalid intent: '{intent}'. Must be one of {VALID_INTENTS}")
        
        log = ex.get("expected_log_status", "")
        if log not in VALID_LOG_STATUSES:
            errors.append(f"{prefix} Invalid log_status: '{log}'. Must be one of {VALID_LOG_STATUSES}")
        
        trans = ex.get("expected_transition", "")
        if trans not in VALID_TRANSITIONS:
            errors.append(f"{prefix} Invalid transition: '{trans}'. Must be one of {VALID_TRANSITIONS}")
        
        turn = ex.get("turn_type", "")
        if turn not in ("single", "multi"):
            errors.append(f"{prefix} Invalid turn_type: '{turn}'. Must be 'single' or 'multi'")
        
        diff = ex.get("difficulty", "")
        if diff not in ("easy", "medium", "hard"):
            errors.append(f"{prefix} Invalid difficulty: '{diff}'")
        
        # --- Intent → log_status consistency ---
        if intent in INTENT_TO_LOG:
            expected_log = INTENT_TO_LOG[intent]
            # Special case: BUSY + rebuttal used
            state = ex.get("verification_state", {})
            if intent == "BUSY" and state.get("busy_rebuttal_used"):
                expected_log = "other"
            if log != expected_log:
                errors.append(f"{prefix} Intent {intent} should have log_status='{expected_log}', got '{log}'")
        
        # --- Intent → transition consistency ---
        if intent in INTENT_TO_TRANSITION:
            expected_trans = INTENT_TO_TRANSITION[intent]
            state = ex.get("verification_state", {})
            if intent == "BUSY" and state.get("busy_rebuttal_used"):
                expected_trans = "Other End Call"
            if trans != expected_trans:
                errors.append(f"{prefix} Intent {intent} should have transition='{expected_trans}', got '{trans}'")
        
        # --- Conversation history format ---
        history = ex.get("conversation_history", "")
        if not history.startswith("AGENT:"):
            errors.append(f"{prefix} conversation_history must start with 'AGENT:'")
        if turn == "multi" and history.count("\n") < 2:
            warnings.append(f"{prefix} Multi-turn example has fewer than 3 lines of history")
        if turn == "single" and "\nCUSTOMER:" in history:
            warnings.append(f"{prefix} Single-turn example has CUSTOMER: in history (should be single exchange)")
        
        # --- CONTINUE examples need agent response ---
        if trans == "CONTINUE" and not ex.get("expected_agent_response"):
            warnings.append(f"{prefix} CONTINUE transition should have expected_agent_response")
        
        # --- End-call examples should NOT have agent response ---
        if trans != "CONTINUE" and ex.get("expected_agent_response"):
            warnings.append(f"{prefix} End-call transition shouldn't have expected_agent_response (static nodes handle it)")
        
        # --- State consistency checks ---
        state = ex.get("verification_state", {})
        if intent == "VERIFIED_BUSY" and not state.get("name_confirmed"):
            # Check if clear confirm is in the utterance itself
            utt_lower = utt.lower()
            has_clear = any(p in utt_lower for p in ["yes this is", "this is him", "this is her", "that's right", "that's correct", "yes speaking", "that's me", "you got him", "you got her", "this is she"])
            if not has_clear:
                errors.append(f"{prefix} VERIFIED_BUSY but name_confirmed=false and no clear confirm in utterance")
        
        if intent == "THIRD_PARTY_END" and not state.get("callback_given"):
            # Check if it's a "doesn't know consumer" case (that's OK without callback)
            utt_lower = utt.lower()
            doesnt_know = any(p in utt_lower for p in ["wrong number", "no one by that name", "never heard", "don't know"])
            if not doesnt_know:
                warnings.append(f"{prefix} THIRD_PARTY_END but callback_given=false. Make sure third party doesn't know consumer.")
        
        if intent == "HOSTILE" and state.get("de_escalation_count", 0) < 5:
            errors.append(f"{prefix} HOSTILE intent requires de_escalation_count >= 5, got {state.get('de_escalation_count', 0)}")
        
        # --- Tags validation ---
        for tag in ex.get("tags", []):
            if tag not in VALID_TAGS:
                warnings.append(f"{prefix} Unknown tag: '{tag}'")
        
        # --- DNC should NEVER map to verified ---
        if intent == "DNC" and log == "verified":
            errors.append(f"{prefix} CRITICAL: DNC intent mapped to verified!")
        
        # --- Count tracking ---
        intent_counts[intent] = intent_counts.get(intent, 0) + 1
        difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1
        turn_counts[turn] = turn_counts.get(turn, 0) + 1
    
    # --- Distribution checks ---
    print("=" * 60)
    print("DISTRIBUTION ANALYSIS")
    print("=" * 60)
    
    print(f"\nIntent distribution ({len(all_examples)} total):")
    MINIMUM = {
        "DNC": 15, "CLEAR_CONFIRM": 10, "WEAK_CONFIRM": 10, "QUESTION": 10,
        "BUSY": 8, "VERIFIED_BUSY": 8, "UNAVAILABLE": 8, "WRONG_NUMBER": 6,
        "WANTS_HUMAN": 6, "HOSTILE": 4, "REFUSE_VERIFY": 4, "THIRD_PARTY_END": 4,
    }
    for intent in VALID_INTENTS:
        count = intent_counts.get(intent, 0)
        minimum = MINIMUM.get(intent, 0)
        status = "OK" if count >= minimum else f"NEED {minimum - count} MORE"
        bar = "#" * min(count, 30)
        print(f"  {intent:20s}: {count:3d}  {bar}  {status}")
    
    print(f"\nDifficulty: easy={difficulty_counts['easy']} medium={difficulty_counts['medium']} hard={difficulty_counts['hard']}")
    target_easy = int(len(all_examples) * 0.4)
    target_hard = int(len(all_examples) * 0.25)
    if difficulty_counts["hard"] < target_hard:
        warnings.append(f"Need more 'hard' examples. Have {difficulty_counts['hard']}, target {target_hard}+")
    
    print(f"Turn types: single={turn_counts['single']} multi={turn_counts['multi']}")
    if turn_counts["multi"] < len(all_examples) * 0.3:
        warnings.append(f"Need more multi-turn examples. Have {turn_counts['multi']}, target {int(len(all_examples) * 0.3)}+")
    
    # --- Report ---
    print(f"\n{'=' * 60}")
    print(f"VALIDATION RESULTS")
    print(f"{'=' * 60}")
    
    if errors:
        print(f"\n{len(errors)} ERRORS (must fix):")
        for e in errors:
            print(f"  X {e}")
    
    if warnings:
        print(f"\n{len(warnings)} WARNINGS (should fix):")
        for w in warnings[:20]:
            print(f"  ! {w}")
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")
    
    if not errors:
        print(f"\n  ALL {len(all_examples)} EXAMPLES PASS VALIDATION")
    
    return len(errors), len(warnings)


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTA Synthetic Data Generator")
    parser.add_argument("--count", type=int, default=45, help="Number of synthetic examples to generate")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="openai")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing examples")
    parser.add_argument("--human-file", default="examples_human.json")
    parser.add_argument("--synthetic-file", default="examples_synthetic.json")
    args = parser.parse_args()
    
    if args.validate_only:
        paths = [args.human_file]
        if os.path.exists(args.synthetic_file):
            paths.append(args.synthetic_file)
        validate_examples(paths)
    else:
        # Generate
        generate_synthetic(args.human_file, args.count, args.provider, args.model)
        # Then validate everything
        paths = [args.human_file]
        if os.path.exists(args.synthetic_file):
            paths.append(args.synthetic_file)
        print("\n")
        validate_examples(paths)

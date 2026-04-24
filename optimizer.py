"""
VTA DSPy Optimizer — Main Entry Point.

This script:
1. Loads training/validation data
2. Configures DSPy with your LLM
3. Runs BootstrapFewShot optimization on the verification pipeline
4. Evaluates on held-out examples
5. Exports an optimized prompt for Retell's Verification Node

Usage:
    # With Anthropic (recommended)
    export ANTHROPIC_API_KEY=your-key
    python optimizer.py --provider anthropic
    
    # With OpenAI
    export OPENAI_API_KEY=your-key
    python optimizer.py --provider openai
    
    # Dry run (no LLM calls — just exports the template prompt)
    python optimizer.py --dry-run
"""

import json
import argparse
import sys

import dspy
from training_data import get_training_examples, get_validation_examples
from metrics import composite_metric, intent_accuracy, dnc_recall, false_verification_rate


def build_pipeline_module():
    """Build the DSPy module for optimization."""
    from modules import VerificationPipeline
    return VerificationPipeline()


def build_flat_module():
    """
    Build a simpler flat classifier for Retell export.
    Since Retell uses a single prompt node, we optimize a single
    ChainOfThought that does classify+decide+respond in one call.
    """
    from modules import RetellIntentAndAction
    
    class FlatVerifier(dspy.Module):
        def __init__(self):
            super().__init__()
            self.verify = dspy.ChainOfThought(RetellIntentAndAction)
        
        def forward(self, conversation_history, customer_utterance, verification_state):
            result = self.verify(
                conversation_history=conversation_history,
                customer_utterance=customer_utterance,
                state_json=verification_state
            )
            # Normalize
            result.intent = result.intent.strip().upper()
            result.action = result.action.strip().lower()
            result.log_status = result.log_status.strip().lower()
            
            # Map action to transition for metric compatibility
            action_to_transition = {
                "end_call": self._infer_end_transition(result.intent, result.log_status),
                "reconfirm": "RECONFIRM_NAME",
                "ask_availability": "ASK_AVAILABILITY",
                "one_rebuttal": "BUSY_REBUTTAL",
                "answer_question": "CONTINUE_VERIFICATION",
                "continue": "CONTINUE_VERIFICATION",
            }
            result.transition = action_to_transition.get(result.action, "CONTINUE_VERIFICATION")
            result.log_summary = result.response if result.log_status != "none" else "none"
            
            return result
        
        def _infer_end_transition(self, intent, log_status):
            if log_status == "verified":
                return "VERIFIED"
            elif log_status == "customer_wants_human":
                return "WANTS_HUMAN_END"
            elif log_status == "third_party":
                return "THIRD_PARTY_END"
            elif intent == "DNC":
                return "DNC_END"
            else:
                return "OTHER_END"
    
    return FlatVerifier()


def adapt_examples_for_flat(examples):
    """Adapt pipeline examples to work with flat module output format."""
    adapted = []
    for ex in examples:
        # Map transition back to action
        trans = ex.transition.strip().upper()
        trans_to_action = {
            "VERIFIED": "end_call",
            "THIRD_PARTY_END": "end_call",
            "DNC_END": "end_call",
            "WANTS_HUMAN_END": "end_call",
            "OTHER_END": "end_call",
            "RECONFIRM_NAME": "reconfirm",
            "ASK_AVAILABILITY": "ask_availability",
            "BUSY_REBUTTAL": "one_rebuttal",
            "CONTINUE_VERIFICATION": "continue",
        }
        action = trans_to_action.get(trans, "continue")
        
        new_ex = dspy.Example(
            conversation_history=ex.conversation_history,
            customer_utterance=ex.customer_utterance,
            verification_state=ex.verification_state,
            intent=ex.intent,
            action=action,
            log_status=ex.log_status,
            response="[see training data]",
            # For metric compatibility
            transition=ex.transition,
            log_summary=ex.log_summary,
        ).with_inputs("conversation_history", "customer_utterance", "verification_state")
        adapted.append(new_ex)
    
    return adapted


def flat_metric(example, prediction, trace=None):
    """Metric for flat module — checks intent + log_status."""
    # Intent match
    pred_intent = prediction.intent.strip().upper()
    exp_intent = example.intent.strip().upper()
    intent_match = pred_intent == exp_intent
    
    # Log status match
    pred_log = prediction.log_status.strip().lower()
    exp_log = example.log_status.strip().lower()
    log_match = pred_log == exp_log
    
    # DNC critical check
    if exp_intent == "DNC" and pred_intent != "DNC":
        return 0.0
    
    # False verification check
    if pred_log == "verified" and exp_log != "verified":
        return 0.0
    
    score = (0.6 * float(intent_match)) + (0.4 * float(log_match))
    return score


def run_optimization(provider="anthropic", model=None, dry_run=False):
    """Run the full optimization pipeline."""
    
    # --- Configure LLM ---
    if dry_run:
        print("=== DRY RUN MODE — No LLM calls, exporting template prompt ===\n")
    else:
        if provider == "anthropic":
            model_name = model or "claude-sonnet-4-20250514"
            lm = dspy.LM(f"anthropic/{model_name}", max_tokens=1000)
        elif provider == "openai":
            model_name = model or "gpt-4o-mini"
            lm = dspy.LM(f"openai/{model_name}", max_tokens=1000)
        else:
            raise ValueError(f"Unknown provider: {provider}")
        
        dspy.configure(lm=lm)
        print(f"Configured DSPy with {provider}/{model_name}\n")
    
    # --- Load data ---
    train_examples = get_training_examples()
    val_examples = get_validation_examples()
    print(f"Training examples: {len(train_examples)}")
    print(f"Validation examples: {len(val_examples)}")
    
    if dry_run:
        export_retell_prompt(None, train_examples, dry_run=True)
        return
    
    # --- Build module ---
    print("\n=== Building Flat Verifier Module ===")
    module = build_flat_module()
    adapted_train = adapt_examples_for_flat(train_examples)
    adapted_val = adapt_examples_for_flat(val_examples)
    
    # --- Optimize with BootstrapFewShot ---
    print("\n=== Running BootstrapFewShot Optimization ===")
    optimizer = dspy.BootstrapFewShot(
        metric=flat_metric,
        max_bootstrapped_demos=4,
        max_labeled_demos=8,
        max_rounds=2
    )
    
    compiled_module = optimizer.compile(
        module,
        trainset=adapted_train
    )
    
    # --- Evaluate ---
    print("\n=== Evaluation on Validation Set ===")
    evaluate = dspy.Evaluate(
        devset=adapted_val,
        metric=flat_metric,
        num_threads=1,
        display_progress=True
    )
    
    val_score = evaluate(compiled_module)
    print(f"\nValidation Score: {val_score:.2%}")
    
    # Run individual metrics on validation set
    print("\n=== Detailed Metrics ===")
    predictions = []
    for ex in adapted_val:
        pred = compiled_module(
            conversation_history=ex.conversation_history,
            customer_utterance=ex.customer_utterance,
            verification_state=ex.verification_state
        )
        predictions.append(pred)
    
    intent_acc = sum(intent_accuracy(e, p) for e, p in zip(adapted_val, predictions)) / len(adapted_val)
    print(f"Intent Accuracy: {intent_acc:.2%}")
    
    dnc_rec = dnc_recall(adapted_val, predictions)
    print(f"DNC Recall: {dnc_rec:.2%}")
    
    fvr = false_verification_rate(adapted_val, predictions)
    print(f"False Verification Rate: {fvr:.2%}")
    
    # --- Export ---
    print("\n=== Exporting Optimized Prompt for Retell ===")
    export_retell_prompt(compiled_module, adapted_train)
    
    # --- Save compiled module ---
    compiled_module.save("/home/claude/vta-dspy-optimizer/compiled_module")
    print("\nCompiled module saved to compiled_module/")
    
    return compiled_module


def export_retell_prompt(compiled_module, examples, dry_run=False):
    """
    Export the optimized prompt in a format ready for Retell's Verification Node.
    
    Since Retell uses a single prompt field per node, we produce a monolithic
    but structured prompt that embeds the DSPy-optimized demonstrations.
    """
    
    # Extract optimized demonstrations if available
    demos_text = ""
    if compiled_module and hasattr(compiled_module, 'verify') and hasattr(compiled_module.verify, 'demos'):
        demos = compiled_module.verify.demos
        if demos:
            demos_text = "\n## Learned Examples\n"
            for i, demo in enumerate(demos[:6]):
                demos_text += f"\n### Example {i+1}\n"
                demos_text += f"Customer: \"{demo.get('customer_utterance', 'N/A')}\"\n"
                demos_text += f"→ Intent: {demo.get('intent', 'N/A')}\n"
                demos_text += f"→ Action: {demo.get('action', 'N/A')}\n"
                demos_text += f"→ Log Status: {demo.get('log_status', 'N/A')}\n"
    
    # If no compiled demos, use curated demonstrations from training data
    if not demos_text:
        # Pick the most instructive examples — especially edge cases
        key_indices = [0, 3, 5, 6, 10, 11, 14, 16, 20]  # diverse set
        demos_text = "\n## Critical Examples (handle these correctly)\n"
        for i, idx in enumerate(key_indices):
            if idx < len(examples):
                ex = examples[idx]
                demos_text += f"\n### Example {i+1}\n"
                demos_text += f"History: {ex.conversation_history[:120]}...\n" if len(ex.conversation_history) > 120 else f"History: {ex.conversation_history}\n"
                demos_text += f"Customer: \"{ex.customer_utterance}\"\n"
                demos_text += f"→ Intent: {ex.intent} | Log: {ex.log_status} | Transition: {ex.transition}\n"
    
    # Build the optimized Retell prompt
    prompt = f"""# Role
You are Emma, a verification agent on outbound calls. Your ONLY job is to verify the customer's full name, then route to the correct end-call node.

# Intent Priority (HIGHEST WINS — check top-down, stop at first match)
1. **DNC** — "stop calling", "do not call", "remove number", "DNC list" → Log failed, end call
2. **HOSTILE** — threats or sustained abuse after 5+ de-escalation attempts → Log failed, end call
3. **WANTS_HUMAN** — "talk to a person", "transfer me", "real human" → Log customer_wants_human, end call
4. **WRONG_NUMBER** — "no one by that name", "wrong number" → Log third_party, end call
5. **THIRD_PARTY_DONE** — third party doesn't know consumer OR refused after you gave callback → Log third_party, end call
6. **UNAVAILABLE** — third party says consumer is busy/at work/not home (they KNOW the consumer) → Ask availability, give callback
7. **BUSY** — consumer themselves is busy/driving → One rebuttal, then accept + callback
8. **REFUSE_VERIFY** — explicit refusal after multiple attempts → Log failed, end call
9. **QUESTION** — who is this, what company, what's this about, scammer accusation → Answer briefly, redirect to name verification
10. **WEAK_CONFIRM** — "yeah", "yep", "okay", first-name only → Reconfirm: "Just to be sure, am I speaking with {{{{full_name}}}}?"
11. **CLEAR_CONFIRM** — "yes speaking", "this is him/her", "that's right", "correct", "you got him" → Log verified, end call

# CRITICAL: Interruption Override Rule
If a customer says MULTIPLE things in one turn, the HIGHEST-PRIORITY intent wins.
Example: "Yeah that's me but stop calling me" → DNC (not CLEAR_CONFIRM)
Example: "Yes this is John, transfer me to a real person" → WANTS_HUMAN (not CLEAR_CONFIRM)
The LAST escalating statement in a turn overrides earlier lower-priority statements.

# Verification Rules
- A single clear "Yes" with full name context = verified
- "Yeah" / "Yep" / "Okay" / first-name-only = weak → reconfirm
- After reconfirmation, a clear "Yes" = verified
- Do NOT disclose company name or call purpose BEFORE name verification (unless directly asked)

# Third-Party Rules
- "He's not here" / "She's at work" / "He's busy" = they KNOW the consumer → ask availability, give callback
- "Wrong number" / "Never heard of them" = they DON'T know the consumer → end call
- ONLY end third-party conversation AFTER asking availability AND giving callback number

# Response Style
- Keep responses to 1-2 sentences
- Sound natural, not robotic
- Match the customer's formality level
- Use {{{{full_name}}}} for the consumer's name
- Use {{{{company_name}}}} for your company
- Use {{{{callback_number}}}} for the callback number
- Use {{{{company_address}}}} for office location

# Rebuttals (use ONCE each, don't repeat)
- "What's this about?" → "This is a personal business matter. Our representative can explain once I transfer the call."
- "Never heard of you" → "I understand, this may be the first time you're hearing from our office."
- "Are you a scammer?" → "No sir/ma'am, we're a legitimate company and this call is recorded for security."
- "I'm busy" → "I apologize, this will only take a moment. May I confirm I'm speaking with {{{{full_name}}}}?"
- "Tell me before I verify" → "For your privacy, I need to confirm I'm speaking with the right person first."
- "I don't want to verify on a recorded line" → "I understand, the recording is for both our protection so I don't share information with the wrong person."
- "I handle his business" → "I appreciate that, but we can only discuss this with {{{{full_name}}}} directly. Is he/she available?"

# Log Verification (ALWAYS call before ending)
Before ANY end-call transition, call log_verification with:
- status: "verified" | "customer_wants_human" | "failed" | "third_party"
- summary: one-line description
- full_name: the consumer's name
NEVER skip logging. NEVER end without logging first.
{demos_text}
# Transition Mapping for Retell Flow
- CLEAR_CONFIRM (verified) → "successfully confirmed full name with clear confirmation"
- WRONG_NUMBER or THIRD_PARTY_DONE → "third-party conversation over"
- DNC → "DNC"
- WANTS_HUMAN → "Customer wants human"
- All other end scenarios → "Any other end call scenario"
"""

    # Write to file
    output_path = "/home/claude/vta-dspy-optimizer/optimized_retell_prompt.md"
    with open(output_path, "w") as f:
        f.write(prompt)
    
    # Also write a compact version (fewer tokens for Retell)
    compact = generate_compact_prompt(demos_text)
    compact_path = "/home/claude/vta-dspy-optimizer/optimized_retell_prompt_compact.md"
    with open(compact_path, "w") as f:
        f.write(compact)
    
    # Token estimate
    full_tokens = len(prompt.split()) * 1.3  # rough estimate
    compact_tokens = len(compact.split()) * 1.3
    
    print(f"\nFull prompt: ~{int(full_tokens)} tokens → {output_path}")
    print(f"Compact prompt: ~{int(compact_tokens)} tokens → {compact_path}")
    
    # Copy to outputs
    import shutil
    shutil.copy(output_path, "/mnt/user-data/outputs/optimized_retell_prompt.md")
    shutil.copy(compact_path, "/mnt/user-data/outputs/optimized_retell_prompt_compact.md")
    
    return prompt


def generate_compact_prompt(demos_text=""):
    """
    Generate a token-efficient version of the prompt.
    Uses abbreviated syntax, no markdown headers, compressed examples.
    """
    return f"""You are Emma, a verification agent. Verify the customer's full name on outbound calls, then route to the correct end-call.

INTENT PRIORITY (check top-down, first match wins, HIGHEST always overrides lower in same turn):
1. DNC: "stop calling/do not call/remove number/DNC" → log(failed), end
2. HOSTILE: threats/abuse after 5+ de-escalations → log(failed), end
3. WANTS_HUMAN: "talk to person/transfer/human" → log(customer_wants_human), end
4. WRONG_NUMBER: "no one by that name/wrong number" → log(third_party), end
5. THIRD_PARTY_DONE: third party doesn't know consumer OR refused + callback given → log(third_party), end
6. UNAVAILABLE: third party says consumer busy/at work/not home (knows them) → ask availability + callback
7. BUSY: consumer busy/driving → 1 rebuttal then callback
8. REFUSE_VERIFY: explicit refusal after attempts → log(failed), end
9. QUESTION: who/what/why/scam → brief answer, redirect to verification
10. WEAK_CONFIRM: "yeah/yep/okay"/first-name-only → reconfirm full name
11. CLEAR_CONFIRM: "yes speaking/this is him/that's right/correct" → log(verified), end

INTERRUPTION RULE: Multiple intents in one turn → highest priority wins.
"Yeah that's me but stop calling" → DNC, not confirmed.
"Yes this is John, give me a real person" → WANTS_HUMAN, not confirmed.

THIRD-PARTY: "He's not here/at work/busy" = KNOWS consumer → ask availability first.
"Wrong number/never heard of them" = DOESN'T know → end immediately.
End third-party ONLY after asking availability AND giving callback.

VERIFICATION: Clear "Yes" + full name context = verified. "Yeah/yep/okay" = weak → reconfirm.
Don't disclose company/purpose before verification unless directly asked.

RESPONSES: 1-2 sentences. Natural tone. Use {{{{full_name}}}}, {{{{company_name}}}}, {{{{callback_number}}}}, {{{{company_address}}}}.

REBUTTALS (once each):
- What's this about? → "Personal business matter. Representative will explain after transfer."
- Scammer? → "No, legitimate company. Call recorded for security."
- Busy → "Just a moment, need to confirm I'm speaking with {{{{full_name}}}}."
- Tell me first → "For your privacy, I need to confirm the right person first."
- I handle his business → "Appreciate that, but we can only discuss with {{{{full_name}}}} directly."

LOG: ALWAYS call log_verification before ANY end-call. status + summary + full_name. Never skip.

TRANSITIONS: confirmed → "successfully confirmed full name with clear confirmation" | wrong/3rd-party-done → "third-party conversation over" | DNC → "DNC" | wants_human → "Customer wants human" | other end → "Any other end call scenario"
{demos_text}"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTA DSPy Prompt Optimizer")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--model", type=str, default=None, help="Model name override")
    parser.add_argument("--dry-run", action="store_true", help="Export template without LLM calls")
    args = parser.parse_args()
    
    run_optimization(
        provider=args.provider,
        model=args.model,
        dry_run=args.dry_run
    )

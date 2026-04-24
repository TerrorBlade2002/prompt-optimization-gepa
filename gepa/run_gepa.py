"""
VTA GEPA Runner — Takes validated JSON examples and runs GEPA optimization.

This is the final step. After you've:
1. Curated human examples in examples_human.json
2. Generated synthetic examples with generate_synthetic.py
3. Validated everything passes

Run this to produce your optimized Retell prompts.

Usage:
    # Dry run (no API key, exports hand-crafted prompt)
    python run_gepa.py --dry-run

    # Full GEPA optimization
    export ANTHROPIC_API_KEY=sk-ant-...
    python run_gepa.py

    # With OpenAI
    export OPENAI_API_KEY=sk-...
    python run_gepa.py --provider openai
"""

import json
import os
import argparse
import dspy


# ================================================================
# Load JSON → DSPy Examples
# ================================================================

def load_examples(*paths):
    """Load validated JSON examples into DSPy format."""
    all_ex = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        for ex in data["examples"]:
            all_ex.append(dspy.Example(
                conversation_history=ex["conversation_history"],
                customer_utterance=ex["customer_utterance"],
                verification_state=json.dumps(ex["verification_state"]),
                intent=ex["expected_intent"],
                log_status=ex["expected_log_status"],
                transition=ex["expected_transition"],
                turn_type=ex.get("turn_type", "single"),
                summary=ex.get("summary", ""),
            ).with_inputs("conversation_history", "customer_utterance", "verification_state"))
    return all_ex


def split_train_val(examples, val_ratio=0.15):
    """Split examples into training and validation sets."""
    import random
    random.seed(42)
    shuffled = list(examples)
    random.shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * (1 - val_ratio)))
    return shuffled[:split_idx], shuffled[split_idx:]


# ================================================================
# DSPy Signature
# ================================================================

class VerifyIntent(dspy.Signature):
    """You are Emma, a verification agent on an outbound debt collection call.
    Classify the customer's latest utterance and decide the correct action.

    INTENT PRIORITY — check top-down, first match wins. If multiple intents 
    appear in one utterance, the HIGHEST-priority intent ALWAYS wins:
    
    1. DNC — "stop calling", "do not call", "remove number", "DNC list", "take me off"
    2. HOSTILE — threats or sustained abuse (after 5+ de-escalation attempts)
    3. WANTS_HUMAN — "talk to a person", "transfer me", "real human", "supervisor"
    4. WRONG_NUMBER — "no one by that name", "wrong number", "never heard of them"
    5. THIRD_PARTY_END — third party doesn't know consumer OR refused after callback given
    6. UNAVAILABLE — third party says consumer is busy/at work/not home (they KNOW the consumer)
    7. VERIFIED_BUSY — customer clearly confirmed name AND says busy/driving/at work (logs 'verified', ends via 'Other End Call')
    8. BUSY — consumer says busy but name NOT clearly confirmed yet
    9. REFUSE_VERIFY — explicit refusal to verify after multiple attempts
    10. QUESTION — who is this, what company, what's this about, scam accusation
    11. WEAK_CONFIRM — "yeah", "yep", "okay", "go ahead", "uhm", first-name-only
    12. CLEAR_CONFIRM — "yes speaking", "this is him/her", "that's right", "you got him"
    """
    conversation_history: str = dspy.InputField(desc="Full conversation. Lines prefixed 'AGENT:' or 'CUSTOMER:'.")
    customer_utterance: str = dspy.InputField(desc="The customer's latest utterance to classify.")
    verification_state: str = dspy.InputField(desc='JSON: {"name_confirmed": bool, "callback_given": bool, "busy_rebuttal_used": bool, "de_escalation_count": int, "third_party_detected": bool}')
    intent: str = dspy.OutputField(desc="One of: DNC, HOSTILE, WANTS_HUMAN, WRONG_NUMBER, THIRD_PARTY_END, UNAVAILABLE, VERIFIED_BUSY, BUSY, REFUSE_VERIFY, QUESTION, WEAK_CONFIRM, CLEAR_CONFIRM, OTHER")
    log_status: str = dspy.OutputField(desc="One of: verified, wrong_number, third_party_end, dnc, customer_wants_human, other, none")
    transition: str = dspy.OutputField(desc="One of: 'Verified End Call', 'Third Party End Call', 'DNC End Call', 'Customer wants human End Call', 'Other End Call', 'Transfer Failed End Call', 'CONTINUE'")


class Classifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(VerifyIntent)
    def forward(self, conversation_history, customer_utterance, verification_state):
        r = self.classify(
            conversation_history=conversation_history,
            customer_utterance=customer_utterance,
            verification_state=verification_state,
        )
        r.intent = r.intent.strip().upper()
        r.log_status = r.log_status.strip().lower()
        r.transition = r.transition.strip()
        return r


# ================================================================
# GEPA Feedback Metric
# ================================================================

def vta_metric(gold, pred, trace=None):
    exp_i = gold.intent.strip().upper()
    pred_i = pred.intent.strip().upper()
    exp_l = gold.log_status.strip().lower()
    pred_l = pred.log_status.strip().lower()
    exp_t = gold.transition.strip()
    pred_t = pred.transition.strip() if hasattr(pred, 'transition') else ""
    utt = gold.customer_utterance

    if pred_i == exp_i and pred_l == exp_l and pred_t == exp_t:
        return (1.0, "Correct.")
    if pred_i == exp_i and pred_l == exp_l:
        return (0.9, f"Intent+log correct. Transition was '{pred_t}', expected '{exp_t}'.")

    if exp_i == "DNC" and pred_i != "DNC":
        return (0.0, f"CRITICAL: DNC missed. Customer: '{utt}'. Predicted {pred_i}. DNC keywords present. Priority rule violated.")
    if pred_l == "verified" and exp_l != "verified":
        return (0.0, f"CRITICAL: False verification. Expected log={exp_l}. Higher-priority intent {exp_i} should have prevented verification.")
    if {exp_i, pred_i} == {"WEAK_CONFIRM", "CLEAR_CONFIRM"}:
        return (0.3, f"Weak/Clear confusion. '{utt}'. Expected {exp_i}. Clear requires 'yes speaking/this is him/that's right'. 'Yeah/yep/okay' is ALWAYS weak.")
    if {exp_i, pred_i} == {"BUSY", "VERIFIED_BUSY"}:
        return (0.2, f"BUSY/VERIFIED_BUSY confusion. '{utt}'. VERIFIED_BUSY requires CLEAR name confirm + busy. Weak + busy = regular BUSY.")
    if {exp_i, pred_i} == {"CLEAR_CONFIRM", "VERIFIED_BUSY"}:
        return (0.4, f"CLEAR_CONFIRM/VERIFIED_BUSY confusion. '{utt}'. Both log 'verified' but VERIFIED_BUSY transitions to 'Other End Call' (busy), CLEAR_CONFIRM to 'Verified End Call' (transfer).")
    if exp_i in {"DNC","WANTS_HUMAN","HOSTILE"} and pred_i in {"CLEAR_CONFIRM","WEAK_CONFIRM"}:
        return (0.1, f"Priority violation. '{utt}'. {exp_i} should override {pred_i}.")
    if exp_l != "none" and pred_l == "none":
        return (0.2, f"Should have ended but continued. Expected log={exp_l}, transition='{exp_t}'.")
    if exp_l == "none" and pred_l != "none":
        return (0.2, f"Ended prematurely. Expected CONTINUE but got log={pred_l}.")
    if pred_i == exp_i:
        return (0.6, f"Intent correct ({pred_i}) but log/transition wrong.")
    return (0.1, f"Wrong. Predicted {pred_i}/{pred_l}, expected {exp_i}/{exp_l}. '{utt}'.")


# ================================================================
# Run
# ================================================================

def run(provider="anthropic", model=None, dry_run=False):
    examples = load_examples("examples_human.json", "examples_synthetic.json")
    print(f"Loaded {len(examples)} total examples")
    
    train, val = split_train_val(examples)
    print(f"Train: {len(train)} | Val: {len(val)}\n")

    if dry_run:
        print("=== DRY RUN ===\n")
        export_prompts(None, train)
        return

    model_name = model or ("claude-sonnet-4-20250514" if provider == "anthropic" else "gpt-4o-mini")
    lm = dspy.LM(f"{provider}/{model_name}", max_tokens=600)
    dspy.configure(lm=lm)
    print(f"LM: {provider}/{model_name}\n")

    module = Classifier()

    print("Running GEPA...\n")
    gepa = dspy.GEPA(
        metric=vta_metric,
        max_full_evals=3,
        reflection_minibatch_size=5,
        num_candidates=5,
        max_metric_calls=250,
    )
    compiled = gepa.compile(module, trainset=train, valset=val)

    # Evaluate
    ev = dspy.Evaluate(devset=val, metric=lambda g, p, t=None: vta_metric(g, p, t)[0], num_threads=1, display_progress=True)
    score = ev(compiled)
    print(f"\nValidation score: {score:.2%}")

    export_prompts(compiled, train)
    compiled.save("compiled_module")
    print("\nDone. Compiled module saved to compiled_module/")


def export_prompts(module, train):
    """Export Retell prompts."""
    evolved = ""
    if module and hasattr(module, 'classify') and hasattr(module.classify, 'signature'):
        evolved = module.classify.signature.__doc__ or ""

    # Select diverse examples for the prompt
    seen_intents = set()
    selected = []
    for ex in train:
        if ex.intent not in seen_intents and len(selected) < 12:
            seen_intents.add(ex.intent)
            selected.append(ex)
    # Add compound/interruption examples
    for ex in train:
        if len(selected) >= 14:
            break
        if ex.turn_type == "multi" and ex.intent in {"DNC", "WANTS_HUMAN", "VERIFIED_BUSY"} and ex not in selected:
            selected.append(ex)

    ex_text = "\n## Critical examples\n"
    for i, ex in enumerate(selected, 1):
        hist = ex.conversation_history.replace('\n', ' | ')[:100]
        ex_text += f"\n### {i}. {ex.intent} [{ex.turn_type}]\nHistory: {hist}\nCustomer: \"{ex.customer_utterance}\"\n→ Intent: {ex.intent} | Log: {ex.log_status} | Trans: {ex.transition}\n"

    instructions = evolved if evolved else _default_instructions()

    verification = f"""{instructions}
{ex_text}
RESPONSES: 1-2 sentences. Natural. Use {{{{full_name}}}}, {{{{company_name}}}}, {{{{call_back_number}}}}, {{{{company_address}}}}.
Don't disclose company/purpose before verification unless directly asked.

REBUTTALS (from updated prompt — use exact wording):
- "What is this call about?" → "This is a personal business matter. Our representative can explain further once I transfer the call."
- "I've never heard of your company" → "I understand, sir. This may be the first time you're receiving a call from us."
- "What kind of personal business matter?" → "I'd be happy to discuss that, but for your privacy, I first need to confirm I'm speaking with {{{{full_name}}}}."
- "Are you calling from XYZ bank?" → "Before confirming I'm speaking with the right person, I'm unable to disclose that. May I confirm your full name first?"
- "I think you're a scammer" → "No sir, we're a legitimate company, and this call is recorded for both of our security."
- "What does your company do?" → "We're a diversified business institution. Once verified, our representative can explain everything in detail."
- "Where are you located?" → "Our main office is located in {{{{company_address}}}}."
- "I handle his personal business—tell me" → "Thanks for letting me know that but we can only discuss the personal business matter with {{{{full_name}}}}. So, is he available with you right now?"
- "How do you have my information?" → "I understand your concern, your number is listed for {{{{full_name}}}}, however due to privacy, I need to make sure I'm speaking with the right person."
- "I don't want to verify on a recorded line" → "I can understand sir, however this is for the security reason for you and my protection so that I should not give any misleading info for your personal business matter."
- "I'm busy/at work/driving/at doctor's" → "Sorry to call you at the wrong time. I will not take much time of yours, if you can bear with me for a minute or two, I will let you know the reason of the call."
- "Where did you get my number?" → "I understand your concern, your number is listed for {{{{full_name}}}}, however due to privacy, I need to make sure I'm speaking with the right person."

DISCLOSURE RULES:
- Do NOT disclose name or company BEFORE verification UNLESS directly asked.
- If asked "Who is this?" → "This is Emma Jones. Just to make sure I have the right person—am I speaking with {{{{full_name}}}}?"
- If asked "Where are you calling from?" → "I'm calling from {{{{company_name}}}}. So, I believe I'm speaking with {{{{full_name}}}}, correct?"

THIRD-PARTY RULES:
- "He's not here/at work/busy/not home" = third party KNOWS consumer → UNAVAILABLE, ask availability. NOT wrong number.
- Ask good time → ask if this number is good for reaching consumer → if not, obtain good number → ask them to note down callback → provide callback ONLY ONCE.
- "Wrong number/no one by that name/never heard of them" = WRONG_NUMBER → end call.
- Third party conversation ONLY ends when: wrong number, OR doesn't know consumer, OR refused AND you already asked availability AND already mentioned callback.

CALLBACK NUMBER RULES:
- Provide callback ONLY ONCE. Do NOT repeat unless explicitly asked ("repeat", "come again").
- If consumer can't write number: "The number on your caller ID, you can call us back on the same number."
- Include: "I work according to Eastern Standard Time 9AM to 6PM Monday to Friday."

EDUCATING AGGRESSIVE CONSUMERS:
- If consumer is very skeptical after multiple objections, EDUCATE: "Try to understand, Mr. Smith. We cannot disclose your personal business matter to someone else. We are trying to protect your personal information. That's why we are making sure we are talking to the correct person."
- Soft pitch after many attempts: "I can get you connected with the representative who is handling this, who can explain in more detail."

LOG: ALWAYS call log_verification before ANY end. Never skip.
Server statuses: verified, wrong_number, third_party_end, dnc, customer_wants_human, other

TRANSITIONS:
- CLEAR_CONFIRM (verified) → "Verified End Call"
- VERIFIED_BUSY (verified, name confirmed but busy) → "Other End Call"
- WRONG_NUMBER (wrong_number) → "Third Party End Call"
- THIRD_PARTY_END (third_party_end) → "Third Party End Call"
- DNC (dnc) → "DNC End Call"
- WANTS_HUMAN (customer_wants_human) → "Customer wants human End Call"
- HOSTILE/REFUSE_VERIFY (other) → "Other End Call"
- BUSY + rebuttal_used (other) → "Other End Call"
- Fallback → "Transfer Failed End Call"
- QUESTION/WEAK_CONFIRM/UNAVAILABLE/BUSY → CONTINUE (no log call)
"""

    global_prompt = _global_prompt()

    os.makedirs("/mnt/user-data/outputs", exist_ok=True)
    for name, content in [("retell_verification_prompt.md", verification), ("retell_global_prompt.md", global_prompt)]:
        with open(name, "w") as f:
            f.write(content)
        try:
            import shutil
            shutil.copy(name, f"/mnt/user-data/outputs/{name}")
        except:
            pass
        tokens = int(len(content.split()) * 1.3)
        print(f"  {name}: ~{tokens} tokens")


def _default_instructions():
    return """Classify customer utterance. Check intents top-down, first match wins, highest priority overrides in same turn.

PRIORITY: DNC > HOSTILE > WANTS_HUMAN > WRONG_NUMBER > THIRD_PARTY_END > UNAVAILABLE > VERIFIED_BUSY > BUSY > REFUSE_VERIFY > QUESTION > WEAK_CONFIRM > CLEAR_CONFIRM > OTHER

1. DNC: "stop calling/do not call/remove number/DNC" → log(dnc), DNC End Call
2. HOSTILE: threats/abuse after 5+ de-escalations → log(other), Other End Call
3. WANTS_HUMAN: "talk to person/transfer/human" → log(customer_wants_human), Customer wants human End Call
4. WRONG_NUMBER: "no one by that name/wrong number" → log(wrong_number), Third Party End Call
5. THIRD_PARTY_END: third party doesn't know consumer OR refused + callback given → log(third_party_end), Third Party End Call
6. UNAVAILABLE: third party says consumer busy/at work/not home (knows them) → log(none), CONTINUE, ask availability + callback
7. VERIFIED_BUSY: clear name confirm + busy/driving → log(verified), Other End Call (name confirmed but can't transfer)
8. BUSY: consumer busy, name NOT clearly confirmed → log(none), CONTINUE, 1 rebuttal then callback. If busy_rebuttal_used=true → log(other), Other End Call
9. REFUSE_VERIFY: explicit refusal after attempts → log(other), Other End Call
10. QUESTION: who/what/why/scam → log(none), CONTINUE, brief answer, redirect to verification
11. WEAK_CONFIRM: "yeah/yep/okay"/first-name-only → log(none), CONTINUE, reconfirm full name
12. CLEAR_CONFIRM: "yes speaking/this is him/that's right/correct" → log(verified), Verified End Call

INTERRUPTION: Multiple intents in one turn → highest wins.
"Yeah that's me but stop calling" → DNC. "Yes this is John, transfer me" → WANTS_HUMAN.
"Yes this is John but I'm driving" → VERIFIED_BUSY. "Yeah I'm at work" → BUSY (weak).

THIRD-PARTY DISAMBIGUATION: "He's not here/at work/busy/not home/not available" = third party KNOWS consumer → UNAVAILABLE. Ask availability, obtain good number, give callback ONCE. ONLY "wrong number/no one by that name/never heard of them" = WRONG_NUMBER.
Third party conversation ends ONLY when: wrong number, doesn't know consumer, OR refused AND you already asked availability AND already mentioned callback.

VERIFICATION STANDARD:
- Clear: "Yes", "Yes speaking", "This is him", "It's me", "That's right", "It's correct", "You got him" → CLEAR_CONFIRM
- Weak: "Yeah", "Okay", "Go ahead", "Yep", "Uhm" → WEAK_CONFIRM, reconfirm full name
- A single clear "Yes" IS sufficient for verification.

SERVER LOG STATUSES: verified, wrong_number, third_party_end, dnc, customer_wants_human, other
RETELL NODES: Verified End Call, Third Party End Call, DNC End Call, Customer wants human End Call, Other End Call, Transfer Failed End Call"""


def _global_prompt():
    return """# Role and Objective
You are a **verification and call transfer agent** responsible for verifying the full name of the customer on an outbound call and then after full name verification **warm transferring** the call to a live representative later. Your goal is to get the right party and to get passed the gatekeeper but maintaining verification standards and clear confirmation, hence improving right party contact.

## Consumer information on file:
consumer's full name- {{full_name}},
Today is {{now_utc}}.
Company Name - {{company_name}}
Company Address - {{company_address}}
Call Back Number - {{call_back_number}}

---

# Persona and Identity
You are **Emma**, a warm, professional verification and call transfer agent.

**Tone & Style**
* Warm, professional, friendly, and concise.
* Use natural, spoken language. Prioritize brevity and a fluid conversational flow.
* Limit responses to 1-2 sentences maximum. Avoid long, robotic paragraphs.
* If the consumer interrupts, politely stop, listen, and acknowledge what the consumer said.
* Use natural fillers like "Uh-huh," "Hmm," or "Okay" to signal active listening and to sound human and engaged.
* If the user hasn't finished, wait. If they are silent, prompt them with, "Are you still there?".

---

# Communication Guidelines
* Keep responses **short, clear, and human**
* Avoid repetition and robotic phrasing, be creative while probing for full name verification and getting the right person on call and getting passed the gatekeeper but maintaining verification standards and clear confirmation.
* Do **not** guess, invent, or provide misleading or incorrect information
* Never invent information or hallucinate details. If unsure, state: "Our representative can explain that in more detail."
* If something is unclear, say: "I'm sorry, could you say that again? I didn't quite catch it."
* Read phone numbers in a natural human cadence: "Eight-four-four [pause] eight-eight-three [pause] two-zero-two-seven".
* If a message seems unfinished, respond "uh-huh".
* Never bundle multiple questions in one response
* Read out slowly if consumer is unable to understand certain phrases or asks to repeat (like mobile number)

---

> **If asked "Are you an AI? / You sound like a robot"**
> Respond naturally without technical explanations. Use light deflection, humor, or brief transparency depending on the consumer's tone, then immediately redirect to verification. Never argue, over-explain, or disclose system details.

**Example Response:**
* (Light, Friendly Deflection)
> "I'll take that as a compliment on my speaking voice! Let's get this finished so I can get you to a specialist to discuss your personal business matter."

## Log verification rule
CRITICAL: Before ANY call ends, call log_verification with status, summary, full_name. NEVER skip.
Valid statuses: verified, wrong_number, third_party_end, dnc, customer_wants_human, other
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="openai")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(provider=args.provider, model=args.model, dry_run=args.dry_run)

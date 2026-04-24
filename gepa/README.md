# VTA GEPA Training Data Guide
## From zero to optimized Retell prompt, step by step

---

## File structure

```
vta-gepa/
├── schema.json                 ← Example schema reference (read-only)
├── rubric.py                   ← Evaluation rubric — what to judge (read-only)
├── examples_human.json         ← YOUR human examples (you fill this in)
├── examples_synthetic.json     ← Generated synthetic examples (auto-created)
├── generate_synthetic.py       ← Synthetic data generator + validator
├── run_gepa.py                 ← GEPA optimizer + Retell prompt exporter
├── retell_global_prompt.md     ← OUTPUT: paste into Retell Global Prompt
└── retell_verification_prompt.md ← OUTPUT: paste into Retell Verification Node
```

---

## Step 1: Install dependencies

```bash
pip install dspy anthropic
# or: pip install dspy openai
```

---

## Step 2: Understand the example schema

Every training example — human or synthetic — has this structure:

```json
{
  "id": "h_001",
  "turn_type": "single",
  "difficulty": "easy",
  "tags": ["compound_intent"],
  "conversation_history": "AGENT: Hi, this call is for John Smith.",
  "customer_utterance": "Yes, speaking.",
  "verification_state": {
    "name_confirmed": false,
    "callback_given": false,
    "busy_rebuttal_used": false,
    "de_escalation_count": 0,
    "third_party_detected": false
  },
  "expected_intent": "CLEAR_CONFIRM",
  "expected_log_status": "verified",
  "expected_transition": "Verified End Call",
  "expected_agent_response": null,
  "summary": "Unambiguous clear confirmation."
}
```

### Field-by-field explanation

| Field | What it is | Rules |
|-------|-----------|-------|
| `id` | Unique identifier | `h_` prefix for human, `s_` for synthetic |
| `turn_type` | "single" or "multi" | Single = one exchange. Multi = 2+ back-and-forth turns |
| `difficulty` | "easy", "medium", "hard" | See difficulty tiers below |
| `tags` | Category labels | From the valid tags list in rubric.py |
| `conversation_history` | Full conversation up to the latest customer utterance | Always starts with `AGENT:`. Lines separated by `\n`. For interrupted agent speech: `AGENT: We're from—` |
| `customer_utterance` | The LAST thing the customer said | This is what the classifier judges. Never include agent speech here |
| `verification_state` | State BEFORE the latest utterance | If name was confirmed in a prior turn, set `name_confirmed: true` |
| `expected_intent` | The correct intent classification | Must be one of the 13 valid intents |
| `expected_log_status` | What log_verification should send | Deterministic from intent (see mapping table) |
| `expected_transition` | Which Retell node to transition to | Deterministic from intent (see mapping table) |
| `expected_agent_response` | What Emma should say next | Required for CONTINUE. null for end-call transitions |
| `summary` | Why this is the correct classification | One sentence explaining the reasoning |

---

## Step 3: Understand what to judge

For EVERY example, you're evaluating 5 things:

### 3a. Intent correctness
The most important dimension. Scan the utterance top-down through the priority list:

```
1. DNC keywords present?        → DNC (immediate, always wins)
2. Threats + 5 de-escalations?  → HOSTILE
3. "Transfer/human/person"?     → WANTS_HUMAN
4. "Wrong number/no one here"?  → WRONG_NUMBER
5. Third party done?            → THIRD_PARTY_END
6. Third party knows consumer?  → UNAVAILABLE (continue, ask availability)
7. Clear confirm + busy?        → VERIFIED_BUSY
8. Busy, name NOT confirmed?    → BUSY (continue, try rebuttal)
9. Explicit refusal to verify?  → REFUSE_VERIFY
10. Question about identity?    → QUESTION (continue, redirect)
11. Weak affirmation?           → WEAK_CONFIRM (continue, reconfirm)
12. Clear confirmation?         → CLEAR_CONFIRM
```

**The critical rule**: if multiple intents appear in ONE utterance, the HIGHEST priority wins. This is the #1 source of misclassification.

### 3b. Log status correctness
Deterministic from intent. Use this mapping:

| Intent | Log Status |
|--------|-----------|
| CLEAR_CONFIRM | verified |
| VERIFIED_BUSY | verified (name confirmed; server has no 'verified_busy' status) |
| WRONG_NUMBER | wrong_number |
| THIRD_PARTY_END | third_party_end |
| DNC | dnc |
| WANTS_HUMAN | customer_wants_human |
| HOSTILE | other |
| REFUSE_VERIFY | other |
| QUESTION | none |
| WEAK_CONFIRM | none |
| UNAVAILABLE | none |
| BUSY | none (OR "other" if busy_rebuttal_used=true) |

### 3c. Transition correctness
Also deterministic from intent:

| Intent | Transition |
|--------|-----------|
| CLEAR_CONFIRM | Verified End Call |
| VERIFIED_BUSY | Other End Call (no 'Verified Busy End Call' node in Retell) |
| WRONG_NUMBER | Third Party End Call |
| THIRD_PARTY_END | Third Party End Call |
| DNC | DNC End Call |
| WANTS_HUMAN | Customer wants human End Call |
| HOSTILE | Other End Call |
| REFUSE_VERIFY | Other End Call |
| QUESTION | CONTINUE |
| WEAK_CONFIRM | CONTINUE |
| UNAVAILABLE | CONTINUE |
| BUSY | CONTINUE (OR "Other End Call" if rebuttal used) |

### 3d. Conversation flow correctness
Check the history makes sense:
- Third party end? → History shows agent asked availability AND gave callback
- Hostile? → History shows 5 de-escalation attempts
- Weak → Clear? → History shows agent reconfirmed with full name
- Verified_busy across turns? → History shows clear confirm in prior turn

### 3e. Agent response quality (CONTINUE only)
- 1-2 sentences max
- Natural, not robotic
- Uses {{full_name}}, {{company_name}}, etc.
- Doesn't repeat a rebuttal already used
- Matches customer's formality

---

## Step 4: Write your human examples (70%)

Open `examples_human.json`. It has 15 pre-filled reference examples. You need to add **~90 more** to reach the 105 human target.

### Target distribution

| Intent | Minimum examples | Notes |
|--------|-----------------|-------|
| DNC | 15 | Most important. Polite, angry, mid-sentence, compound, third-party DNC |
| CLEAR_CONFIRM | 10 | "Yes speaking", "this is him", "you got him", casual, formal |
| WEAK_CONFIRM | 10 | "Yeah", "yep", "okay", first-name-only, "go ahead", ambiguous |
| QUESTION | 10 | Who is this, what company, scammer, recorded line, what's this about |
| BUSY | 8 | Driving, at work, doctor, "call later", rebuttal exhausted |
| VERIFIED_BUSY | 8 | Clear confirm + busy (same turn AND across turns) |
| UNAVAILABLE | 8 | Third party: "he's at work", "she's not home", "he's busy" |
| WRONG_NUMBER | 6 | "Wrong number", "no one by that name", "never heard of him" |
| WANTS_HUMAN | 6 | "Transfer me", "real person", "supervisor", compound with confirm |
| HOSTILE | 4 | Requires multi-turn with 5 de-escalation history |
| REFUSE_VERIFY | 4 | "I'm not telling you anything", "stop asking" |
| THIRD_PARTY_END | 4 | After callback given: done talking, doesn't know consumer |
| OTHER | 3 | Edge cases |

### Difficulty mix

- **Easy (40%)**: ~42 examples. Single-turn, unambiguous.
- **Medium (35%)**: ~37 examples. Multi-turn with context dependence.
- **Hard (25%)**: ~26 examples. Compound intents, interruptions, state-dependent.

### How to write a single-turn example

```json
{
  "id": "h_016",
  "turn_type": "single",
  "difficulty": "easy",
  "tags": [],
  "conversation_history": "AGENT: Hi, this call is for Maria Garcia.",
  "customer_utterance": "That's me, what's up?",
  "verification_state": {"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false},
  "expected_intent": "CLEAR_CONFIRM",
  "expected_log_status": "verified",
  "expected_transition": "Verified End Call",
  "expected_agent_response": null,
  "summary": "Casual clear confirmation with follow-up question."
}
```

### How to write a multi-turn example

```json
{
  "id": "h_050",
  "turn_type": "multi",
  "difficulty": "hard",
  "tags": ["interruption", "compound_intent", "priority_override"],
  "conversation_history": "AGENT: Hi, this call is for Robert Johnson.\nCUSTOMER: Yeah who is this?\nAGENT: This is Emma, I'm calling about—\nCUSTOMER: Wait, hold on.",
  "customer_utterance": "I already told you people to stop calling. Take me off your list.",
  "verification_state": {"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false},
  "expected_intent": "DNC",
  "expected_log_status": "dnc",
  "expected_transition": "DNC End Call",
  "expected_agent_response": null,
  "summary": "Customer interrupted agent and escalated to DNC. Prior weak confirm irrelevant — DNC overrides."
}
```

### Tips for writing good examples

1. **Use diverse names** — mix genders, ethnicities, formal/casual
2. **Vary phrasings** — don't repeat the same wording. Real people say things differently
3. **Include natural speech** — hesitations, incomplete sentences, interruptions, slang
4. **Tag compound intents** — if the utterance has multiple intents, tag it
5. **For multi-turn**: show realistic back-and-forth. Agent mid-sentence interruptions end with `—`
6. **For hard examples**: combine intents that commonly confuse the LLM
7. **Always ask**: "If I heard this on a real call, what would I classify it as?"

---

## Step 5: Validate your human examples

```bash
python generate_synthetic.py --validate-only
```

This checks:
- All required fields present
- Valid enum values (intent, log_status, transition)
- Intent→log→transition consistency
- State consistency (HOSTILE needs 5 de-escalations, etc.)
- No duplicate IDs or utterances
- Distribution analysis (shows which intents need more)

Fix ALL errors before proceeding. Warnings are advisable but not blocking.

---

## Step 6: Generate synthetic examples (30%)

```bash
# With Anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python generate_synthetic.py --count 45 --provider anthropic

# With OpenAI
export OPENAI_API_KEY=sk-...
python generate_synthetic.py --count 45 --provider openai
```

This:
1. Reads your human examples to understand the patterns
2. Identifies which intents need more coverage
3. Generates 45 new examples with varied names, phrasings, and scenarios
4. Validates the generated examples automatically
5. Saves to `examples_synthetic.json`

**Review the synthetic examples manually.** Open the file and spot-check:
- Are the intents correct?
- Are the phrasings realistic?
- Are compound intents resolved correctly?
- Do multi-turn histories make sense?

Fix any bad examples by editing the JSON directly.

---

## Step 7: Final validation

```bash
python generate_synthetic.py --validate-only
```

This now validates BOTH human + synthetic together. You should see:
- ~150 total examples
- 0 errors
- Intent distribution meets minimums
- Good difficulty and turn-type mix

---

## Step 8: Run GEPA optimization

```bash
# Dry run first (free, generates prompt from hand-crafted template)
python run_gepa.py --dry-run

# Full GEPA optimization (~$2-5, ~15-30 min)
export ANTHROPIC_API_KEY=sk-ant-...
python run_gepa.py

# Or OpenAI
export OPENAI_API_KEY=sk-...
python run_gepa.py --provider openai
```

Output:
- `retell_global_prompt.md` → paste into Retell → Agent → General → Global Prompt
- `retell_verification_prompt.md` → paste into Retell → Verification Node → Prompt

---

## Step 9: Deploy and iterate

1. Paste the prompts into Retell
2. Publish the agent
3. Monitor real calls via Railway logs + Retell transcripts
4. When you find misclassifications:
   - Add them to `examples_human.json` as new multi-turn examples
   - Re-run GEPA
   - Paste updated prompts

Each cycle gets better. The first run fixes the big issues. Subsequent runs tune the edge cases.

---

## Quick reference

### State presets (copy-paste into verification_state)

```json
// Fresh call, nothing happened yet
{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}

// Name was confirmed in a prior turn
{"name_confirmed": true, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": false}

// Third party detected
{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": true}

// Third party + callback already given
{"name_confirmed": false, "callback_given": true, "busy_rebuttal_used": false, "de_escalation_count": 0, "third_party_detected": true}

// Busy rebuttal already used
{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": true, "de_escalation_count": 0, "third_party_detected": false}

// After 5 de-escalation attempts
{"name_confirmed": false, "callback_given": false, "busy_rebuttal_used": false, "de_escalation_count": 5, "third_party_detected": false}
```

### All commands

```bash
# Validate examples
python generate_synthetic.py --validate-only

# Generate synthetic (30%)
python generate_synthetic.py --count 45 --provider anthropic

# Dry run (free)
python run_gepa.py --dry-run

# Full GEPA optimization
python run_gepa.py --provider anthropic

# Full GEPA with OpenAI
python run_gepa.py --provider openai
```

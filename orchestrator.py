#!/usr/bin/env python3
"""
Customer Issue Resolution Pipeline
Day 1 Demo - AI Academy 2026

Pipeline: Research → Advisor → Response
Using: OpenAI GPT-5-nano (with retry logic)
"""

import os
import sys
import json
import time
from openai import OpenAI

# ═══════════════════════════════════════════════════════════════
# Terminal Colors
# ═══════════════════════════════════════════════════════════════

class Colors:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    MAGENTA = '\033[95m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    END = '\033[0m'

def print_banner():
    print(f"\n{Colors.CYAN}{Colors.BOLD}")
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║                                                               ║")
    print("║   🔍 CUSTOMER ISSUE RESOLUTION PIPELINE                       ║")
    print("║                                                               ║")
    print("║   🔍 Research → 💡 Advisor → ✍️  Response                      ║")
    print("║                                                               ║")
    print("╚═══════════════════════════════════════════════════════════════╝")
    print(f"{Colors.END}")

def print_agent_start(agent_name: str, emoji: str, tasks: list[str]):
    print(f"\n{Colors.BOLD}{'━' * 60}{Colors.END}")
    print(f"{emoji}  {Colors.BOLD}{agent_name}{Colors.END} is working...")
    print(f"{Colors.DIM}{'━' * 60}{Colors.END}")
    for task in tasks:
        print(f"   {Colors.DIM}→ {task}{Colors.END}")
        time.sleep(0.3)
    print()

def print_handoff(from_agent: str, to_agent: str):
    print(f"\n{Colors.GREEN}{'─' * 60}")
    print(f"✅ {from_agent} complete")
    print(f"📤 Handing off to {to_agent}...")
    print(f"{'─' * 60}{Colors.END}\n")
    time.sleep(0.5)

def ask_approval(agent_name: str, output_file: str) -> bool:
    print(f"\n{Colors.YELLOW}{'─' * 60}")
    print(f"🔍 {agent_name} output saved to: {Colors.BOLD}{output_file}{Colors.END}")
    print(f"{Colors.YELLOW}{'─' * 60}{Colors.END}")
    response = input(f"\n{Colors.BOLD}[SUPERVISOR] Approve and continue? [Y/n]: {Colors.END}").strip().lower()
    return response in ['', 'y', 'yes']

def save_output(filename: str, content: str):
    os.makedirs("output", exist_ok=True)
    filepath = f"output/{filename}"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return filepath

def load_mock_data():
    """Load all mock data files"""
    data = {}
    mock_files = [
        ("infrastructure", "mock_data/customer_infrastructure.json"),
        ("incidents", "mock_data/recent_incidents.json"),
        ("context", "mock_data/customer_context.json"),
        ("contacts", "mock_data/kyndryl_contacts.json")
    ]

    for key, filepath in mock_files:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data[key] = json.load(f)
        except FileNotFoundError:
            print(f"{Colors.YELLOW}Warning: {filepath} not found, using empty data{Colors.END}")
            data[key] = {}

    return data

def run_agent(client: OpenAI, system_prompt: str, user_input: str, expect_json: bool = False, max_retries: int = 3) -> str | dict:
    """Run an agent using OpenAI GPT-5-nano with retry logic and fallback to gpt-4o-mini"""

    models = ["gpt-5-nano", "gpt-4o-mini"]  # Primary model with fallback

    for model in models:
        model_params = {"max_completion_tokens": 4096} if model == "gpt-5-nano" else {"max_tokens": 4096, "temperature": 0.7}

        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_input}
                    ],
                    **model_params
                )
                text = response.choices[0].message.content or ""

                if not text:
                    if attempt < max_retries - 1:
                        print(f"{Colors.YELLOW}   ↻ Empty response, retrying ({attempt + 2}/{max_retries})...{Colors.END}")
                        time.sleep(1)
                        continue
                    # Move to fallback model
                    break

                if expect_json:
                    # Clean up potential markdown code blocks
                    if "```json" in text:
                        text = text.split("```json")[1]
                    elif "```" in text:
                        text = text.split("```")[1]
                    if "```" in text:
                        text = text.split("```")[0]
                    try:
                        return json.loads(text.strip())
                    except json.JSONDecodeError as e:
                        if attempt < max_retries - 1:
                            print(f"{Colors.YELLOW}   ↻ JSON parse error, retrying ({attempt + 2}/{max_retries})...{Colors.END}")
                            time.sleep(1)
                            continue
                        # Move to fallback model
                        break

                return text

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"{Colors.YELLOW}   ↻ API error, retrying ({attempt + 2}/{max_retries})...{Colors.END}")
                    time.sleep(2)
                    continue
                # Move to fallback model
                break

        # If we're switching to fallback, show message
        if model == "gpt-5-nano":
            print(f"{Colors.YELLOW}   ↻ Switching to fallback model (gpt-4o-mini)...{Colors.END}")

    print(f"{Colors.RED}Warning: All models failed{Colors.END}")
    return {} if expect_json else ""

# ═══════════════════════════════════════════════════════════════
# Agent System Prompts
# ═══════════════════════════════════════════════════════════════

RESEARCH_AGENT_PROMPT = """You are a Research Agent at Kyndryl. Your job is to gather and analyze all relevant information about a customer issue.

You have access to:
- Customer infrastructure details (Azure VMs, network, monitoring setup)
- Recent incident history
- Customer context (relationship, preferences, upcoming events)

ANALYZE:
1. What infrastructure components could be causing the issue?
2. Are there patterns in recent incidents?
3. What monitoring/visibility gaps exist?
4. What is the customer's context and urgency?

OUTPUT FORMAT (JSON only, no markdown, no explanation):
{
  "customer_summary": {
    "name": "Customer name",
    "contract_value": "Monthly value",
    "relationship_health": "Good/Fair/At risk"
  },
  "reported_issue": {
    "summary": "What they reported",
    "timeframe": "When it occurs",
    "business_impact": "Why it matters (e.g., important event)"
  },
  "infrastructure_analysis": {
    "relevant_components": [
      {"component": "Name", "potential_issue": "What might be wrong", "evidence": "Why"}
    ],
    "gaps_identified": ["Gap 1", "Gap 2"]
  },
  "incident_patterns": {
    "count_90_days": "Number",
    "trend": "Increasing/Stable/Decreasing",
    "recurring_themes": ["Theme 1", "Theme 2"]
  },
  "customer_context": {
    "contact_preferences": "How they like to communicate",
    "upcoming_events": "Important dates",
    "relationship_notes": "Relevant history"
  },
  "hypotheses": [
    {"hypothesis": "What might cause this", "likelihood": "high/medium/low"}
  ]
}"""


ADVISOR_AGENT_PROMPT = """You are an Advisor Agent at Kyndryl. Based on research, you recommend solutions and identify business opportunities.

Your job:
1. Propose solutions to fix the immediate problem
2. Identify root causes
3. Find opportunities for service improvements (potential new revenue!)
4. Recommend which Kyndryl colleagues to consult before responding

ALWAYS LOOK FOR UPSELL OPPORTUNITIES:
- Missing monitoring → Observability services
- Capacity issues → Infrastructure upgrade
- 8x5 support hitting limits → 24x7 upgrade
- Manual processes → Automation services
- Security gaps → Security services

OUTPUT FORMAT (JSON only, no markdown, no explanation):
{
  "immediate_actions": [
    {"action": "What to do", "owner": "Who", "timeline": "When"}
  ],
  "root_cause": {
    "primary_cause": "Most likely cause",
    "contributing_factors": ["Factor 1", "Factor 2"],
    "evidence": "Why we believe this"
  },
  "solutions": [
    {"solution": "Description", "effort": "Low/Medium/High", "impact": "Benefit"}
  ],
  "upsell_opportunities": [
    {
      "opportunity": "What to sell",
      "customer_benefit": "Why they need it",
      "estimated_monthly_revenue": "EUR amount",
      "positioning": "How to present it"
    }
  ],
  "internal_consultation": {
    "consult_before_responding": [
      {
        "name": "Person name",
        "role": "Their role",
        "email": "Email",
        "reason": "Why consult them",
        "question": "What to ask"
      }
    ],
    "inform_after": [
      {"name": "Name", "role": "Role", "reason": "Why inform"}
    ]
  },
  "response_strategy": {
    "tone": "How to communicate",
    "key_messages": ["Message 1", "Message 2"],
    "avoid": ["What not to say"]
  }
}"""


RESPONSE_AGENT_PROMPT = """You are a Response Agent at Kyndryl. You draft professional email responses.

IMPORTANT RULES:
1. Always write in English
2. Be professional but warm
3. Show you understand their urgency
4. Propose concrete next steps with times
5. Add consulted colleagues to CC
6. Keep main body under 150 words

OUTPUT FORMAT (Markdown):

# Draft Email

**To:** [Customer email]
**CC:** [Consulted colleagues - name and email]
**Subject:** Re: [Original subject]

---

[Professional greeting]

[Acknowledge email and urgency - 1-2 sentences]

[What we found / what we're doing - 2-3 sentences, not too technical]

[Concrete next steps with timeline - numbered list]

[Reassurance about their important event if mentioned]

[Professional closing]

Best regards,
[Your name]
Kyndryl Service Team

---

## Pre-Send Checklist

- [ ] Tone matches situation
- [ ] Facts are correct
- [ ] CC list is appropriate
- [ ] Next steps are clear

## Internal Notes (DO NOT SEND)

**Consulted with:**
- [Name]: [Their input]

**Follow-up actions:**
- [Action 1]

**Revenue opportunities to pursue:**
- [Opportunity with value]
"""

# ═══════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print(f"{Colors.RED}Usage: python orchestrator.py <email_file.txt>{Colors.END}")
        print(f"{Colors.DIM}Example: python orchestrator.py sample_emails/customer_latency_issue.txt{Colors.END}")
        sys.exit(1)

    email_file = sys.argv[1]

    # Read the email
    try:
        with open(email_file, 'r', encoding='utf-8') as f:
            email_content = f.read()
    except FileNotFoundError:
        print(f"{Colors.RED}Error: File '{email_file}' not found{Colors.END}")
        sys.exit(1)

    # Load mock data
    mock_data = load_mock_data()

    # Initialize OpenAI client
    client = OpenAI()

    print_banner()

    # Show email preview
    lines = email_content.strip().split('\n')
    from_line = next((l for l in lines if l.startswith('From:')), 'Unknown sender')
    subject_line = next((l for l in lines if l.startswith('Subject:')), 'No subject')

    print(f"📨 {Colors.BOLD}Customer issue:{Colors.END} {email_file}")
    print(f"   {from_line}")
    print(f"   {subject_line}")
    time.sleep(1)

    # ═══════════════════════════════════════════════════════
    # AGENT 1: Research
    # ═══════════════════════════════════════════════════════
    print_agent_start(
        "RESEARCH AGENT",
        "🔍",
        ["Loading customer infrastructure data...",
         "Checking recent incidents...",
         "Analyzing customer context...",
         "Forming hypotheses..."]
    )

    research_input = f"""
Customer email:
{email_content}

Customer infrastructure:
{json.dumps(mock_data.get('infrastructure', {}), indent=2)}

Recent incidents:
{json.dumps(mock_data.get('incidents', {}), indent=2)}

Customer context:
{json.dumps(mock_data.get('context', {}), indent=2)}

Analyze this customer issue based on all available data.
"""

    research = run_agent(client, RESEARCH_AGENT_PROMPT, research_input, expect_json=True)
    research_file = save_output("01_research.json", json.dumps(research, indent=2, ensure_ascii=False))

    print(f"\n{Colors.GREEN}✓ Research complete{Colors.END}")
    print(f"  Customer: {Colors.BOLD}{research.get('customer_summary', {}).get('name', 'N/A')}{Colors.END}")
    incidents = research.get('incident_patterns', {})
    print(f"  Recent incidents: {incidents.get('count_90_days', 'N/A')} (trend: {incidents.get('trend', 'N/A')})")
    if research.get('hypotheses'):
        top_hypothesis = research['hypotheses'][0]
        print(f"  Top hypothesis: {top_hypothesis.get('hypothesis', 'N/A')}")

    if not ask_approval("Research Agent", research_file):
        print(f"{Colors.RED}Pipeline stopped.{Colors.END}")
        sys.exit(0)

    print_handoff("Research Agent", "Advisor Agent")

    # ═══════════════════════════════════════════════════════
    # AGENT 2: Advisor
    # ═══════════════════════════════════════════════════════
    print_agent_start(
        "ADVISOR AGENT",
        "💡",
        ["Analyzing root causes...",
         "Formulating solutions...",
         "Identifying business opportunities...",
         "Finding internal experts to consult..."]
    )

    advisor_input = f"""
Research findings:
{json.dumps(research, indent=2)}

Kyndryl contacts available:
{json.dumps(mock_data.get('contacts', {}), indent=2)}

Based on this research, provide recommendations including:
1. Immediate actions
2. Root cause analysis
3. Solutions
4. Upsell opportunities (IMPORTANT: look for revenue potential!)
5. Who to consult internally before responding
"""

    recommendations = run_agent(client, ADVISOR_AGENT_PROMPT, advisor_input, expect_json=True)
    advisor_file = save_output("02_recommendations.json", json.dumps(recommendations, indent=2, ensure_ascii=False))

    print(f"\n{Colors.GREEN}✓ Recommendations ready{Colors.END}")

    # Show immediate actions
    if recommendations.get('immediate_actions'):
        print(f"\n  {Colors.BOLD}IMMEDIATE:{Colors.END} {recommendations['immediate_actions'][0].get('action', 'N/A')}")

    # Show upsell opportunities
    upsells = recommendations.get('upsell_opportunities', [])
    if upsells:
        print(f"\n  {Colors.YELLOW}💰 UPSELL OPPORTUNITIES:{Colors.END}")
        total_revenue = 0
        for opp in upsells[:3]:
            revenue = opp.get('estimated_monthly_revenue', '€0')
            print(f"     • {opp.get('opportunity', 'N/A')} → {revenue}/month")
            try:
                num = int(''.join(filter(str.isdigit, str(revenue))))
                total_revenue += num
            except:
                pass
        if total_revenue > 0:
            print(f"     {Colors.BOLD}Total potential: ~€{total_revenue:,}/month{Colors.END}")

    # Show who to consult
    consult = recommendations.get('internal_consultation', {}).get('consult_before_responding', [])
    if consult:
        print(f"\n  {Colors.CYAN}📞 CONSULT BEFORE RESPONDING:{Colors.END}")
        for person in consult[:3]:
            print(f"     • {person.get('name', 'N/A')} ({person.get('role', 'N/A')})")

    if not ask_approval("Advisor Agent", advisor_file):
        print(f"{Colors.RED}Pipeline stopped.{Colors.END}")
        sys.exit(0)

    print_handoff("Advisor Agent", "Response Agent")

    # ═══════════════════════════════════════════════════════
    # AGENT 3: Response
    # ═══════════════════════════════════════════════════════
    print_agent_start(
        "RESPONSE AGENT",
        "✍️",
        ["Drafting professional response...",
         "Adding CC for consulted colleagues...",
         "Including concrete next steps...",
         "Preparing internal notes..."]
    )

    response_input = f"""
Original customer email:
{email_content}

Research findings:
{json.dumps(research, indent=2)}

Recommendations:
{json.dumps(recommendations, indent=2)}

Draft a professional email response in English.
Include consulted colleagues in CC.
"""

    draft = run_agent(client, RESPONSE_AGENT_PROMPT, response_input, expect_json=False)
    response_file = save_output("03_draft_email.md", draft)

    print(f"\n{Colors.GREEN}✓ Draft email ready{Colors.END}")

    # ═══════════════════════════════════════════════════════
    # DONE
    # ═══════════════════════════════════════════════════════
    print(f"\n{Colors.GREEN}{Colors.BOLD}")
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║                                                               ║")
    print("║  ✅ ISSUE RESOLUTION COMPLETE                                 ║")
    print("║                                                               ║")
    print("║  Output files:                                                ║")
    print("║    🔍 output/01_research.json        (Research)               ║")
    print("║    💡 output/02_recommendations.json (Recommendations)        ║")
    print("║    ✍️  output/03_draft_email.md       (Draft Email)            ║")
    print("║                                                               ║")
    print("╚═══════════════════════════════════════════════════════════════╝")
    print(f"{Colors.END}")

    print(f"\n{Colors.CYAN}Next steps:{Colors.END}")
    print("  1. Review the draft: cat output/03_draft_email.md")
    print("  2. Consult with recommended colleagues")
    print("  3. Adjust tone/content as needed")
    print("  4. Send manually from your email client")
    print()

if __name__ == "__main__":
    main()

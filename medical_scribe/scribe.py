"""
Medical Scribe LLM Module
--------------------------
Takes raw doctor consultation notes and returns:
  1. Structured SOAP note
  2. ICD-10 code suggestions
  3. Patient-friendly summary

Usage:
    python scribe.py --text "Patient is a 45yo male with chest pain..."
    python scribe.py --file notes.txt
    python scribe.py  # interactive mode

Requirements:
    pip install anthropic
    export ANTHROPIC_API_KEY=your_key_here
"""

import argparse
import json
import os
import sys

try:
    import anthropic
except ImportError:
    print("ERROR: anthropic package not installed.")
    print("Run: pip install anthropic")
    sys.exit(1)


SYSTEM_PROMPT = """You are an expert medical scribe AI assistant. Your job is to process
raw clinical consultation notes and produce structured, accurate medical documentation.

Always respond with valid JSON in exactly this structure:
{
  "soap_note": {
    "subjective": "Patient's reported symptoms, history, complaints in their own words",
    "objective": "Measurable findings: vitals, exam results, lab values if mentioned",
    "assessment": "Clinical impression, diagnosis or differential diagnoses",
    "plan": "Treatment plan, medications, follow-up, referrals"
  },
  "icd10_suggestions": [
    {"code": "CODE", "description": "Condition name", "confidence": "high/medium/low"}
  ],
  "patient_summary": "Plain English explanation of the visit for the patient (no jargon)",
  "flags": ["Any urgent concerns, drug interactions, or missing critical info"]
}

Rules:
- Only use information explicitly stated in the notes. Do not invent details.
- If a SOAP section has no information, write "Not documented".
- Suggest 1-5 ICD-10 codes most relevant to the presentation.
- Patient summary should be readable by a non-medical person.
- Flags should highlight anything clinically important the doctor may want to review.
"""


def process_notes(raw_notes: str, model: str = "claude-sonnet-4-6") -> dict:
    """Send raw notes to Claude and return structured medical output."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("Get your key at: https://console.anthropic.com")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    message = client.messages.create(
        model=model,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Please process these consultation notes:\n\n{raw_notes}"
            }
        ]
    )

    raw_response = message.content[0].text

    # Strip markdown code fences if present
    if raw_response.startswith("```"):
        lines = raw_response.split("\n")
        raw_response = "\n".join(lines[1:-1])

    return json.loads(raw_response)


def print_output(result: dict):
    """Pretty-print the structured output."""
    sep = "-" * 60

    print("\n" + "=" * 60)
    print("  SOAP NOTE")
    print("=" * 60)
    soap = result.get("soap_note", {})
    print(f"\nSUBJECTIVE:\n  {soap.get('subjective', 'Not documented')}")
    print(f"\nOBJECTIVE:\n  {soap.get('objective', 'Not documented')}")
    print(f"\nASSESSMENT:\n  {soap.get('assessment', 'Not documented')}")
    print(f"\nPLAN:\n  {soap.get('plan', 'Not documented')}")

    print(f"\n{sep}")
    print("  ICD-10 CODE SUGGESTIONS")
    print(sep)
    for suggestion in result.get("icd10_suggestions", []):
        code = suggestion.get("code", "?")
        desc = suggestion.get("description", "")
        conf = suggestion.get("confidence", "")
        print(f"  [{conf.upper()}] {code} — {desc}")

    print(f"\n{sep}")
    print("  PATIENT SUMMARY")
    print(sep)
    print(f"  {result.get('patient_summary', '')}")

    flags = result.get("flags", [])
    if flags:
        print(f"\n{sep}")
        print("  FLAGS / ALERTS")
        print(sep)
        for flag in flags:
            print(f"  ! {flag}")

    print("\n" + "=" * 60 + "\n")


def main():
    ap = argparse.ArgumentParser(
        description="AI Medical Scribe — converts raw notes to structured clinical documentation"
    )
    ap.add_argument("--text", help="Raw consultation notes as a string")
    ap.add_argument("--file", help="Path to a .txt file containing consultation notes")
    ap.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted text")
    ap.add_argument("--model", default="claude-sonnet-4-6", help="Claude model to use")
    args = ap.parse_args()

    # Get input
    if args.text:
        raw_notes = args.text
    elif args.file:
        with open(args.file, "r") as f:
            raw_notes = f.read()
    else:
        print("Enter consultation notes (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "" and lines and lines[-1] == "":
                break
            lines.append(line)
        raw_notes = "\n".join(lines).strip()

    if not raw_notes:
        print("ERROR: No notes provided.")
        sys.exit(1)

    print("\nProcessing notes...")
    result = process_notes(raw_notes, model=args.model)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_output(result)


if __name__ == "__main__":
    main()


import json
from pathlib import Path


def generate_report():
    log_file = Path("token_usage.json")
    
    if not log_file.exists():
        print("No token log found.")
        return
    
    with open(log_file) as f:
        logs = json.load(f)
    
    total_tokens = sum(log['total_tokens'] for log in logs)
    total_cost = (total_tokens / 1_000_000) * 0.375  # GPT-4o-mini pricing
    budget = 10.00
    remaining = budget - total_cost

    
    report = f"""
    
# Token Usage Report

Total Queries:{len(logs)}
Total Tokens: {total_tokens:,}
Total Cost: ${total_cost:.4f}
Budget Used: {(total_cost / budget) * 100:.1f}%
Remaining Budget: ${remaining:.4f} of ${budget:.2f}

"""
    print("=" * 70)    
    print(report)
    print("=" * 70)

    with open("TOKENS_REPORT.md", 'w') as f:
        f.write(report)
    
    print("\nSaved to TOKENS_REPORT.md")


if __name__ == "__main__":
    generate_report()
import json
from typing import Dict, List
from openai import OpenAI
import config


class QueryProcessor:
    
    def __init__(self):
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.total_tokens = 0
        self.model_usage = {"gpt-4o-mini": 0, "gpt-4o": 0}
        
    def extract_intent(self, query: str) -> Dict:
        # Decide which model to use
        model = self._select_model(query)
        
        prompt = self._build_extraction_prompt(query)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system", 
                    "content": "You are an expert at understanding job search intent. Extract all meaningful concepts from queries. Return JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        
        # Track token usage
        self.total_tokens += response.usage.total_tokens
        self.model_usage[model] += response.usage.total_tokens
        self._log_token_usage(response.usage, query, model=model)
        
        # Parse response
        result = json.loads(response.choices[0].message.content)
        return result
    
    def extract_intent_with_context(
        self, 
        query: str, 
        conversation_history: List[Dict]
    ) -> Dict:
        model = config.OPENAI_MODEL_MINI  # Refinements are simpler with context
        
        prompt = self._build_refinement_prompt(query, conversation_history)
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system", 
                    "content": "You are an expert at maintaining context in job search conversations. Update concepts based on user refinements. Return JSON."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        
        # Track token usage
        self.total_tokens += response.usage.total_tokens
        self.model_usage[model] += response.usage.total_tokens
        self._log_token_usage(response.usage, query, model=model, is_refinement=True)
        
        # Parse response
        result = json.loads(response.choices[0].message.content)
        return result
    
    def _select_model(self, query: str) -> str:
        """
        Decide which model to use based on query complexity.
        
        GPT-4o for:
        - Long queries (10+ words)
        - Multiple clauses (contains 'but', 'and', 'or', commas)
        - Ambiguous terms ('something', 'kind of', 'sort of')
        - Negations ('not', 'without', 'except')
        - Abstract concepts ('mission-driven', 'fast-paced', 'culture')
        
        GPT-4o-mini for:
        - Simple queries (< 10 words)
        - Clear role/location combos
        - Straightforward filters
        """
        query_lower = query.lower()
        words = query.split()
        
        # Complexity signals
        is_long = len(words) >= 10
        has_clauses = any(sep in query for sep in [',', ' but ', ' and ', ' or '])
        has_ambiguity = any(term in query_lower for term in [
            'something', 'kind of', 'sort of', 'ish', 'like', 'similar'
        ])
        has_negation = any(neg in query_lower for neg in [
            'not ', 'without', 'except', "don't", 'no ', "isn't", "aren't"
        ])
        has_abstract = any(term in query_lower for term in [
            'mission', 'culture', 'fast-paced', 'work-life', 'innovative',
            'collaborative', 'impact', 'social good', 'purpose'
        ])
        
        # Decision
        complexity_score = sum([
            is_long,
            has_clauses,
            has_ambiguity,
            has_negation,
            has_abstract
        ])
        
        if complexity_score >= 2:
            return config.OPENAI_MODEL_STANDARD  # GPT-4o
        else:
            return config.OPENAI_MODEL_MINI  # GPT-4o-mini
    
    def _build_extraction_prompt(self, query: str) -> str:
        return f"""You are an expert at understanding job search intent. Extract ALL meaningful concepts from this job search query.

Query: "{query}"

CRITICAL: Extract ONLY what the user explicitly said. Do NOT add related or similar terms.

Your task: Identify every concept the user cares about. Be precise, not expansive.

Concepts can include:
- Job roles/functions (e.g., "data scientist", "engineer", "marketing")
- Experience levels (e.g., "senior", "entry level", "5+ years")
- Work arrangements (e.g., "remote", "hybrid", "onsite")
- Locations (e.g., "New York", "east coast", "bay area")
- Company characteristics (e.g., "startup", "mission-driven", "fast-growing")
- Industries (e.g., "healthcare", "fintech", "AI")
- Benefits/culture (e.g., "good work-life balance", "strong benefits")
- Skills (e.g., "Python", "React", "machine learning")
- Anything else meaningful to the search

Guidelines:
- Extract the semantic meaning, not just keywords
- DO NOT add synonyms or related terms the user didn't mention
- If user says "data science", return ONLY "data science", not "data analysis" or "analytics"
- Include implicit concepts (e.g., "VP of Engineering" = "VP level" + "engineering")
- Ignore filler words ("jobs", "roles", "looking for", "find me")

Return format:
{{
  "concepts": ["concept1", "concept2", "concept3", ...]
}}

Examples:

Query: "data science jobs"
{{
  "concepts": ["data science"]
}}

Query: "remote senior data science jobs"
{{
  "concepts": ["remote", "senior level", "data science"]
}}

Query: "VP of Engineering at early-stage startups"
{{
  "concepts": ["VP level", "engineering", "early-stage", "startup"]
}}

Query: "mission-driven nonprofits with good work-life balance"
{{
  "concepts": ["mission-driven", "nonprofit", "work-life balance"]
}}

Query: "entry level marketing roles in the bay area"
{{
  "concepts": ["entry level", "marketing", "bay area"]
}}

Now extract concepts from: "{query}"
"""
    def _build_refinement_prompt(self, query: str, conversation_history: List[Dict]) -> str:
        """Same as before - no changes needed"""
        previous_intent = conversation_history[-1].get('intent', {}) if conversation_history else {}
        previous_concepts = previous_intent.get('concepts', [])
        previous_query = conversation_history[-1].get('query', '') if conversation_history else ''
        
        return f"""Update concepts based on user refinement.

Previous query: "{previous_query}"
Previous concepts: {json.dumps(previous_concepts)}

User refinement: "{query}"

Your task: Return the COMPLETE updated list of concepts.

Rules:
1. KEEP concepts that are still relevant
2. ADD new concepts from the refinement
3. REPLACE concepts that are contradicted

Examples of contradictions:
- Previous: "remote", Refinement: "onsite" → REPLACE "remote" with "onsite"
- Previous: "senior", Refinement: "entry level" → REPLACE "senior" with "entry level"
- Previous: "east coast", Refinement: "west coast" → REPLACE "east coast" with "west coast"

Examples of additions:
- Previous: ["data science"], Refinement: "make it remote" → ["data science", "remote"]
- Previous: ["engineer"], Refinement: "5+ years experience" → ["engineer", "5+ years", "experienced"]

Examples of keeping:
- Previous: ["data science", "remote"], Refinement: "senior level" → ["data science", "remote", "senior level"]

Return the COMPLETE updated concept list:
{{
  "concepts": [...]
}}

Now update concepts for: "{query}"
"""

    def _log_token_usage(self, usage, query: str, model: str, is_refinement: bool = False):
        from pathlib import Path
        from datetime import datetime
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "model": model,
            "type": "refinement" if is_refinement else "initial",
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cumulative_total": self.total_tokens,
            "estimated_cost": self._estimate_call_cost(usage, model)
        }
        
        log_file = config.TOKEN_LOG_FILE
        
        if log_file.exists():
            with open(log_file, 'r') as f:
                logs = json.load(f)
        else:
            logs = []
        
        logs.append(log_entry)
        
        with open(log_file, 'w') as f:
            json.dump(logs, f, indent=2)
    
    def _estimate_call_cost(self, usage, model: str) -> float:
        costs = config.COST_PER_1M_TOKENS.get(model, {"input": 0, "output": 0})
        input_cost = (usage.prompt_tokens / 1_000_000) * costs["input"]
        output_cost = (usage.completion_tokens / 1_000_000) * costs["output"]
        return input_cost + output_cost
    
    def get_total_tokens(self) -> int:
        return self.total_tokens
    
    def get_model_breakdown(self) -> Dict:
        return self.model_usage.copy()
    
    def estimate_cost(self) -> float:
        total_cost = 0.0
        
        for model, tokens in self.model_usage.items():
            costs = config.COST_PER_1M_TOKENS.get(model, {"input": 0, "output": 0})
            # Rough average (60% input, 40% output based on typical patterns)
            avg_cost_per_token = (0.6 * costs["input"] + 0.4 * costs["output"]) / 1_000_000
            total_cost += tokens * avg_cost_per_token
        
        return total_cost
    
    def print_usage_summary(self):
        print("\n" + "="*60)
        print("TOKEN USAGE SUMMARY")
        print("="*60)
        
        for model, tokens in self.model_usage.items():
            if tokens > 0:
                costs = config.COST_PER_1M_TOKENS.get(model, {"input": 0, "output": 0})
                avg_cost = (0.6 * costs["input"] + 0.4 * costs["output"]) / 1_000_000
                model_cost = tokens * avg_cost
                print(f"{model:20s}: {tokens:8,} tokens (${model_cost:.4f})")
        
        print("-"*60)
        print(f"{'TOTAL':20s}: {self.total_tokens:8,} tokens (${self.estimate_cost():.4f})")
        print("="*60 + "\n")
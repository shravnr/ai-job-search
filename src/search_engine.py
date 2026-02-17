import numpy as np
import re
from typing import List, Dict, Optional, Any
from openai import OpenAI
from src.query_processor import QueryProcessor
from src.region_mappings import REGIONS, STATES
import config


class JobSearchEngine:
    def __init__(self, jobs: List[Dict]):
        self.jobs = jobs
        self.query_processor = QueryProcessor()
        self.conversation_history = []
        self.last_results = []
        self.embedding_cache = {}
        self.openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
        
        # Pre-compute embedding matrices
        self.embeddings = {
            'explicit': np.vstack([job['embedding_explicit'] for job in jobs]),
            'inferred': np.vstack([job['embedding_inferred'] for job in jobs]),
            'company': np.vstack([job['embedding_company'] for job in jobs]),
        }
    def _diversify_by_seniority(self, jobs: List[Dict]) -> List[Dict]:
        if len(jobs) <= 20:
            return jobs
        
        buckets = {
            'entry': [], 'mid': [], 'senior': [],
            'manager': [], 'director': [], 'vp': [], 'unknown': []
        }
        
        for job in jobs:
            seniority = job.get('v7_data', {}).get('experience_requirements', {}).get('seniority_level', '')
            seniority = seniority.lower() if seniority else 'unknown'
            
            if 'entry' in seniority or 'junior' in seniority:
                buckets['entry'].append(job)
            elif 'mid' in seniority or 'intermediate' in seniority:
                buckets['mid'].append(job)
            elif 'senior' in seniority or 'staff' in seniority or 'principal' in seniority:
                buckets['senior'].append(job)
            elif 'manager' in seniority:
                buckets['manager'].append(job)
            elif 'director' in seniority:
                buckets['director'].append(job)
            elif 'vp' in seniority or 'vice president' in seniority or 'executive' in seniority:
                buckets['vp'].append(job)
            else:
                buckets['unknown'].append(job)
        
        diversified = []
        order = ['senior', 'mid', 'manager', 'entry', 'director', 'vp', 'unknown']
        
        while len(diversified) < len(jobs):
            added = False
            for level in order:
                if buckets[level]:
                    diversified.append(buckets[level].pop(0))
                    added = True
                    if len(diversified) >= len(jobs):
                        break
            if not added:
                break
        
        return diversified
    # ========== Main Search Methods ==========

    def search(self, query: str) -> List[Dict]:
        """Search for jobs using natural language query."""
        intent = self.query_processor.extract_intent(query)
        concepts = intent.get('concepts', [])
        
        if not concepts:
            return []
        
        # Separate semantic concepts from filter concepts
        semantic_concepts = []
        filter_concepts = []
        
        filter_keywords = [
            'remote', 'hybrid', 'onsite', 'on-site',
            'entry', 'junior', 'senior', 'director', 'vp', 'vice president',
            'visa', 'sponsorship', '401k', 'retirement', 'relocation',
            'k+', 'above', 'below', 'over', 'under', 'salary', 'compensation',
            'startup', 'nonprofit', 'non-profit', 'mission',
        ]
        
        for c in concepts:
            c_lower = c.lower()
            is_filter = any(kw in c_lower for kw in filter_keywords)
            is_noise = self._is_noise(c)
            
            if is_filter or is_noise:
                filter_concepts.append(c)
            else:
                semantic_concepts.append(c)
        
        # Semantic search with ONLY semantic concepts
        if semantic_concepts:
            results = self._search_with_concepts(semantic_concepts)
            results = self._diversify_by_seniority(results) 
        else:
            results = self.jobs[:200]
        
        # Apply filters - pass ALL concepts (not just filter_concepts)
        results = self._apply_filters(results, concepts)  # ← CHANGE THIS
        
        # Store for refinement
        self.last_results = results
        self.conversation_history.append({
            'query': query,
            'intent': intent,
            'num_results': len(results)
        })
        
        return results  
    def refine(self, query: str) -> List[Dict]:
        intent = self.query_processor.extract_intent_with_context(
            query, self.conversation_history
        )
        concepts = intent.get('concepts', [])
        
        if not concepts:
            return self.last_results
        
        previous_concepts = self.conversation_history[-1]['intent'].get('concepts', [])
        
        # Check if role changed (e.g., "data science" → "software engineer")
        if self._role_changed(previous_concepts, concepts):
            # Role changed - do full re-search from scratch
            results = self._search_with_concepts(concepts)
            results = self._apply_filters(results, concepts)
        else:
            # Role didn't change - ONLY filter existing results
            # No semantic re-ranking, no re-searching
            results = self.last_results
            results = self._apply_filters(results, concepts)
        
        # Update state
        self.last_results = results
        self.conversation_history.append({
            'query': query,
            'intent': intent,
            'num_results': len(results)
        })
        
        return results 
    
    # ========== Semantic Search ==========

    def _is_noise(self, concept: str) -> bool:
        noise = ['degree', 'job', 'jobs', 'role', 'roles', 'position', 'positions', 
                'work', 'career', 'opportunity', 'opportunities', 'candidate', 
                'professional', 'individual']
        return concept.lower().strip() in noise
    def _search_with_concepts(self, concepts: List[str]) -> List[Dict]:
        candidates = self.jobs.copy()
        
        # Filter out noise concepts (too generic to be useful)
        meaningful_concepts = [c for c in concepts if not self._is_noise(c)]
        
        if not meaningful_concepts:
            return candidates[:200]
        
        for concept in meaningful_concepts:
            if not candidates:
                break
            
            concept_emb = self._get_embedding(concept)
            scored = []
            
            for job in candidates:
                scores = [
                    self._similarity(concept_emb, job['embedding_explicit']),
                    self._similarity(concept_emb, job['embedding_company']),
                    self._similarity(concept_emb, job['embedding_inferred'])
                ]
                scored.append((job, max(scores)))
            
            scored.sort(key=lambda x: x[1], reverse=True)
            candidates = [job for job, _ in scored[:200 if len(meaningful_concepts) == 1 else 500]]

        return candidates[:200]

    
    # ========== Comprehensive Filtering ==========
    def _rerank_by_semantics(self, jobs: List[Dict], concepts: List[str]) -> List[Dict]:
        if len(jobs) <= 5:
            return jobs  
        
        # Filter out noise and filter-type concepts
        semantic_concepts = []
        for c in concepts:
            if self._is_noise(c):
                continue
            if self._is_filter_concept(c):
                continue
            semantic_concepts.append(c)
        
        if not semantic_concepts:
            return jobs  # No semantic concepts to rank by
        
        # Score each job against semantic concepts
        scored_jobs = []
        
        for job in jobs:
            # Calculate max similarity across all concept embeddings
            max_score = 0.0
            
            for concept in semantic_concepts:
                concept_emb = self._get_embedding(concept)
                
                # Check similarity against all 3 embedding types
                scores = [
                    self._similarity(concept_emb, job['embedding_explicit']),
                    self._similarity(concept_emb, job['embedding_inferred']),
                    self._similarity(concept_emb, job['embedding_company'])
                ]
                
                # Take the best match for this concept
                concept_score = max(scores)
                max_score = max(max_score, concept_score)
            
            scored_jobs.append((job, max_score))
        
        # Sort by score (highest first)
        scored_jobs.sort(key=lambda x: x[1], reverse=True)
        
        # Return re-ordered jobs
        return [job for job, score in scored_jobs]


    def _is_filter_concept(self, concept: str) -> bool:
        c = concept.lower()
        
        filter_keywords = [
            # Workplace
            'remote', 'hybrid', 'onsite', 'on-site',
            
            # Seniority
            'entry', 'junior', 'senior', 'manager', 'director', 
            'vp', 'vice president', 'executive',
            
            # Salary
            'k+', 'above', 'below', 'over', 'under', 
            'salary', 'compensation',
            
            # Benefits
            'visa', 'sponsorship', '401k', 'retirement', 
            'relocation', 'insurance', 'pto', 'vacation',
            
            # Company stage/type (borderline, but treat as filter)
            'startup', 'early stage', 'seed stage',
            
            # Geography (these are filters)
            'bay area', 'new york', 'nyc', 'san francisco',
            'east coast', 'west coast', 'california', 'texas',
            
            # Experience level patterns
            'year', 'years', 'experience'
        ]
        
        return any(keyword in c for keyword in filter_keywords)
    def _filter_mission_driven(self, results: List[Dict], concept: str) -> Optional[List[Dict]]:
        c = concept.lower()
        
        mission_keywords = ['mission', 'social good', 'social impact', 'nonprofit', 
                            'non-profit', 'purpose', 'impact', 'care about']
        
        if not any(kw in c for kw in mission_keywords):
            return None
        
        # Embed the concept and compare against company embeddings
        concept_emb = self._get_embedding(concept)
        
        scored = []
        for job in results:
            company_emb = job['embedding_company']
            score = self._similarity(concept_emb, company_emb)
            scored.append((job, score))
        
        # Sort by company similarity score
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # Keep top 50% or jobs above threshold
        threshold = 0.3
        filtered = [job for job, score in scored if score >= threshold]
        
        # If threshold too strict, take top 10
        if len(filtered) < 10:
            filtered = [job for job, score in scored[:10]]
        
        return filtered if filtered else None
    def _apply_filters(self, results: List[Dict], concepts: List[str]) -> List[Dict]:
        if not results:
            return results
        
        # Pre-process workplace concepts (handle OR logic)
        workplace_concepts = [c.lower() for c in concepts if any(w in c.lower() for w in ['remote', 'hybrid', 'onsite', 'on-site'])]
        has_remote = any('remote' in wc for wc in workplace_concepts)
        has_hybrid = any('hybrid' in wc for wc in workplace_concepts)
        has_onsite = any('onsite' in wc or 'on-site' in wc for wc in workplace_concepts)
        
        # Apply workplace filter if any workplace concepts found
        if workplace_concepts:
            if has_remote and has_hybrid and not has_onsite:
                # User wants remote OR hybrid
                results = [
                    job for job in results
                    if self._find_string_in_nested(job.get('v7_data', {}), 'workplace_type', 'remote') or
                    self._find_string_in_nested(job.get('v7_data', {}), 'workplace_type', 'hybrid')
                ]
            elif has_remote and not has_hybrid and not has_onsite:
                # User wants only remote
                results = [job for job in results 
                        if self._find_string_in_nested(job.get('v7_data', {}), 'workplace_type', 'remote')]
            elif has_hybrid and not has_remote and not has_onsite:
                # User wants only hybrid
                results = [job for job in results 
                        if self._find_string_in_nested(job.get('v7_data', {}), 'workplace_type', 'hybrid')]
            elif has_onsite and not has_remote and not has_hybrid:
                # User wants only onsite
                results = [job for job in results 
                        if self._find_string_in_nested(job.get('v7_data', {}), 'workplace_type', 'onsite')]
        
        # Process other filters
        for concept in concepts:
            if not results:
                break
            
            c = concept.lower()
            
            # Skip workplace concepts (already processed)
            if any(w in c for w in ['remote', 'hybrid', 'onsite', 'on-site']):
                continue
            
            # 1. Seniority Level
            if any(w in c for w in ['entry', 'junior']):
                results = [j for j in results if self._has_value(j, 'seniority_level', 'entry')]
            elif any(w in c for w in ['mid level', 'mid-level']) or \
                any(p in c for p in ['3 year', '4 year', '5 year']):
                results = [j for j in results if self._has_value(j, 'seniority_level', 'mid')]
            elif any(w in c for w in ['senior', 'sr.', 'sr ']):
                results = [j for j in results if self._has_value(j, 'seniority_level', 'senior')]
            elif c.strip() == 'manager' or c in ['manager level', 'management level']:  # ← EXACT MATCH
                results = [j for j in results if self._has_value(j, 'seniority_level', 'manager')]
            elif 'director' in c:
                results = [j for j in results if self._has_value(j, 'seniority_level', 'director')]
            elif 'vp' in c or 'vice president' in c:
                results = [j for j in results if self._has_value(j, 'seniority_level', 'vice president')]
            # 2. Geography
            elif (geo := self._geography_filter(results, c)) is not None:
                results = geo
            
            # 3. Salary
            elif (sal := self._salary_filter(results, c)) is not None:
                results = sal

            # 4. Mission-Driven Companies
            elif (mission := self._filter_mission_driven(results, c)) is not None:
                results = mission
            
            # 5. Company Type
            elif 'startup' in c or 'early stage' in c:
                results = [j for j in results if self._is_startup(j)]
            elif 'nonprofit' in c or 'non-profit' in c:
                results = [j for j in results if self._is_nonprofit(j)]
            
            # 6. Boolean Benefits (LLM-powered)
            else:
                fields = self._get_boolean_fields(results)
                if field := self._map_to_field(c, fields):
                    filtered = [j for j in results if self._has_boolean(j, field)]
                    if filtered:
                        results = filtered
        
        # ========== SEMANTIC RE-RANKING ==========
        # After all filters applied, re-rank by semantic relevance
        # This restores proper ordering that filtering may have disrupted
        if len(results) > 10:
            results = self._rerank_by_semantics(results, concepts)
        
        return results
    def _geography_filter(self, results: List[Dict], concept: str) -> Optional[List[Dict]]:
        # Check regions
        for region, cities in REGIONS.items():
            if region in concept:
                return [j for j in results if self._in_cities(j, cities)]
        
        # Check states
        for abbrev, full in STATES.items():
            if full in concept or f' {abbrev} ' in f' {concept} ':
                return [j for j in results if self._in_state(j, full)]
        
        # Check common cities
        cities = ['new york', 'san francisco', 'los angeles', 'chicago', 'boston', 
                  'seattle', 'austin', 'denver', 'portland', 'atlanta']
        for city in cities:
            if city in concept:
                return [j for j in results if self._in_cities(j, [city])]
        
        return None
    
    def _salary_filter(self, results: List[Dict], concept: str) -> Optional[List[Dict]]:
        # Pattern: "100k+"
        if match := re.search(r'(\d+)k\+', concept):
            min_sal = int(match.group(1)) * 1000
            return [j for j in results if self._salary_above(j, min_sal)]
        
        # Pattern: "above 100k"
        if match := re.search(r'(?:above|over|more than)\s+(\d+)k', concept):
            min_sal = int(match.group(1)) * 1000
            return [j for j in results if self._salary_above(j, min_sal)]
        
        # Pattern: "100-150k"
        if match := re.search(r'(\d+)k?-(\d+)k', concept):
            min_sal = int(match.group(1)) * 1000
            max_sal = int(match.group(2)) * 1000
            return [j for j in results if self._salary_in_range(j, min_sal, max_sal)]
        
        return None
    
    # ========== Filter Helpers ==========
    
    def _has_value(self, job: Dict, key: str, value: str) -> bool:
        data = job.get('v7_data', {})
        
        def search(d):
            if isinstance(d, dict):
                if key in d and isinstance(d[key], str):
                    return value.lower() in d[key].lower()
                return any(search(v) for v in d.values())
            elif isinstance(d, list):
                return any(search(item) for item in d)
            return False
        
        return search(data)
    
    def _has_boolean(self, job: Dict, key: str) -> bool:
        data = job.get('v7_data', {})
        
        def search(d):
            if isinstance(d, dict):
                if key in d and d[key] is True:
                    return True
                return any(search(v) for v in d.values())
            elif isinstance(d, list):
                return any(search(item) for item in d)
            return False
        
        return search(data)
    
    def _in_cities(self, job: Dict, cities: List[str]) -> bool:
        locs = job.get('v7_data', {}).get('work_arrangement', {}).get('workplace_locations', [])
        if not isinstance(locs, list):
            return False
        
        for loc in locs:
            city = loc.get('city', '').lower()
            if any(c in city for c in cities):
                return True
        return False
    
    def _in_state(self, job: Dict, state: str) -> bool:
        locs = job.get('v7_data', {}).get('work_arrangement', {}).get('workplace_locations', [])
        if not isinstance(locs, list):
            return False
        
        for loc in locs:
            if state.lower() in loc.get('state', '').lower():
                return True
        return False
    
    def _salary_above(self, job: Dict, min_sal: int) -> bool:
        sal = job.get('v7_data', {}).get('compensation_and_benefits', {}).get('salary', {})
        if not isinstance(sal, dict):
            return False
        
        high = sal.get('high')
        low = sal.get('low')
        
        # Use the LOW (conservative) - if salary STARTS at 100k+
        if low and high:
            return low >= min_sal  # Conservative: use the minimum
        elif high:
            return high >= min_sal
        elif low:
            return low >= min_sal
        else:
            return False
        
    def _salary_in_range(self, job: Dict, min_sal: int, max_sal: int) -> bool:
        sal = job.get('v7_data', {}).get('compensation_and_benefits', {}).get('salary', {})
        if not isinstance(sal, dict):
            return False
        
        low = sal.get('low')
        high = sal.get('high')
        
        if not low and not high:
            return False
        
        # Check overlap
        return (low and low <= max_sal) and (not high or high >= min_sal) or \
               (high and high >= min_sal) and (not low or low <= max_sal)
    
    def _is_startup(self, job: Dict) -> bool:
        types = job.get('v7_data', {}).get('company_profile', {}).get('organization_types', [])
        if isinstance(types, list):
            return any('startup' in str(t).lower() for t in types)
        return False
    
    def _is_nonprofit(self, job: Dict) -> bool:
        types = job.get('v7_data', {}).get('company_profile', {}).get('organization_types', [])
        if isinstance(types, list):
            return any('nonprofit' in str(t).lower() or 'non-profit' in str(t).lower() for t in types)
        return False
    
    def _get_boolean_fields(self, jobs: List[Dict]) -> set:
        fields = set()
        
        def extract(d):
            if isinstance(d, dict):
                for k, v in d.items():
                    if v is True:
                        fields.add(k)
                    elif isinstance(v, (dict, list)):
                        extract(v)
            elif isinstance(d, list):
                for item in d:
                    extract(item)
        
        for job in jobs[:100]:
            extract(job.get('v7_data', {}))
        
        return fields
    
    def _map_to_field(self, concept: str, fields: set) -> Optional[str]:
        if not fields:
            return None
        
        prompt = f"""Map user concept to database field.

Concept: "{concept}"
Available fields: {', '.join(sorted(fields))}

Return ONLY the exact field name or "NONE".

Examples:
"visa sponsorship" → "visa_sponsorship"
"401k" → "401k_matching"
"remote work" → "NONE"

Match: "{concept}"
Answer:"""

        try:
            resp = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=50
            )
            
            field = resp.choices[0].message.content.strip()
            return field if field != "NONE" and field in fields else None
        except:
            return None
    
    # ========== Embedding Helpers ==========
    
    def _get_embedding(self, concept: str) -> np.ndarray:
        if concept in self.embedding_cache:
            return self.embedding_cache[concept]
        
        # Try representative examples
        examples = self._find_examples(concept)
        if len(examples) >= 5:
            emb = np.mean([j['embedding_explicit'] for j in examples], axis=0)
            self.embedding_cache[concept] = emb
            return emb
        
        # Generate via API
        resp = self.openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=concept
        )
        emb = np.array(resp.data[0].embedding, dtype=np.float32)
        self.embedding_cache[concept] = emb
        return emb
        
    def _find_examples(self, concept: str) -> List[Dict]:
        import random
        
        concept_lower = concept.lower()
        title_matches = []
        
        # Sample 2000 random jobs instead of scanning all
        sample = random.sample(self.jobs, min(2000, len(self.jobs)))
        
        for job in sample:
            v7 = job.get('v7_data', {})
            title = v7.get('job_titles', {}).get('explicit', {}).get('value', '')
            
            if title and concept_lower in title.lower():
                title_matches.append(job)
                if len(title_matches) >= 20:
                    break
        
        return title_matches[:20] if len(title_matches) >= 10 else []

    def _find_string_in_nested(self, data: Any, key: str, value_substring: str) -> bool:
        if isinstance(data, dict):
            # Check current level
            if key in data:
                val = data[key]
                if isinstance(val, str):
                    return value_substring.lower() in val.lower()
            
            # Recurse
            for v in data.values():
                if self._find_string_in_nested(v, key, value_substring):
                    return True
        
        elif isinstance(data, list):
            for item in data:
                if self._find_string_in_nested(item, key, value_substring):
                    return True
        
        return False
    
    def _similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a_norm, b_norm))
    
    # ========== Utilities ==========
    
    def _role_changed(self, old: List[str], new: List[str]) -> bool:
        roles = ['engineer', 'scientist', 'analyst', 'manager', 'developer', 
                 'designer', 'recruiter', 'marketing', 'sales', 'product']
        
        old_r = [c for c in old if any(r in c.lower() for r in roles)]
        new_r = [c for c in new if any(r in c.lower() for r in roles)]
        
        return set(old_r) != set(new_r)
    
    
    def reset_conversation(self):
        self.conversation_history = []
        self.last_results = []
    
    def get_conversation_history(self) -> List[Dict]:
        return self.conversation_history
    
    def get_total_tokens_used(self) -> int:
        return self.query_processor.get_total_tokens()
    
    def get_estimated_cost(self) -> float:
        gpt_cost = self.query_processor.estimate_cost()
        emb_cost = len(self.embedding_cache) * 0.00002
        return gpt_cost + emb_cost
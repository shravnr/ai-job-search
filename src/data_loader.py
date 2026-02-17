import json
import numpy as np
from typing import Dict, List, Optional


class JobsDataLoader:
    
    def __init__(self, jsonl_path: str):
        self.jsonl_path = jsonl_path
        self.jobs = []
        
    def load_jobs(self, max_jobs: Optional[int] = None) -> List[Dict]:
        print(f"Loading jobs from {self.jsonl_path}...")
        
        jobs = []
        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_jobs and i >= max_jobs:
                    break
                
                # Print progress every 1000 jobs
                if (i + 1) % 1000 == 0:
                    print(f"  Loaded {i + 1:,} jobs...", end='\r')
                    
                try:
                    job_data = json.loads(line)
                    parsed_job = self._parse_job(job_data)
                    if parsed_job:
                        jobs.append(parsed_job)
                except Exception as e:
                    print(f"Error parsing job {i}: {e}")
                    continue
        
        print(f"Successfully loaded {len(jobs):,} jobs")
        
        self.jobs = jobs
        return jobs
    def _parse_job(self, job_data: Dict) -> Optional[Dict]:
        try:
            v7_data = job_data.get('v7_processed_job_data', {})
            
            # Extract embeddings (only for performance - convert to NumPy)
            embedding_explicit = v7_data.get('embedding_explicit_vector', [])
            embedding_inferred = v7_data.get('embedding_inferred_vector', [])
            embedding_company = v7_data.get('embedding_company_vector', [])
            
            # Skip jobs without embeddings
            if not embedding_explicit or not embedding_inferred or not embedding_company:
                return None
            
            # Convert to numpy arrays (for fast vector operations)
            embedding_explicit = np.array(embedding_explicit, dtype=np.float16)
            embedding_inferred = np.array(embedding_inferred, dtype=np.float16)
            embedding_company = np.array(embedding_company, dtype=np.float16)
            
            # Store EVERYTHING raw - no assumptions about structure
            parsed_job = {
                'job_id': job_data.get('id', ''),
                'apply_url': job_data.get('apply_url', ''),
                
                # Embeddings (extracted for performance only)
                'embedding_explicit': embedding_explicit,
                'embedding_inferred': embedding_inferred,
                'embedding_company': embedding_company,
                
                # RAW v7 data 
                'v7_data': v7_data
            }
            
            return parsed_job
            
        except Exception as e:
            return None    
            
# AI Job Search Engine

A semantic job search engine that understands natural language queries and supports conversational refinement. Built on top of a 100k job dataset.

## What it does

Search for jobs using plain English and narrow down results through conversation.

The system extracts intent from your query, runs semantic search across job embeddings, and applies filters progressively as you refine.

## How it works

Queries go through three stages. First, GPT extracts precise concepts from the natural language input. Second, semantic search runs cosine similarity against three job embeddings (explicit skills, inferred skills, company profile) using a hybrid strategy that averages dataset embeddings for common concepts and falls back to the API for rare ones. Third, hard filters are applied for workplace type, seniority, geography, salary, and benefits, followed by semantic re-ranking to restore relevance ordering.

The system selects between GPT-4o and GPT-4o-mini based on query complexity, cutting token costs significantly while maintaining quality for ambiguous queries.

## Project Structure

```
src/
  query_processor.py    # Intent extraction, model selection
  search_engine.py      # Semantic search, filtering, re-ranking
  data_loader.py        # Dataset parsing, embedding extraction
  region_mappings.py    # Geographic data
config.py               # Configuration
demo.py                 # Demo script
```

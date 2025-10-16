from core.vector_store import search_similar

queries = [
    "summarize the document",
    "who are Innovate Inc.'s competitors?",
    "what are the weaknesses of Innovate Inc.?",
    "what are the recommendations in the report?"
]

for q in queries:
    print("\n" + "="*80)
    print("QUERY:", q)
    results = search_similar(query_text=q, collection_name="innovate_inc", top_k=2)
    for i, r in enumerate(results, start=1):
        print(f"\nCHUNK {i} (score={r.get('score'):.3f}):")
        print(r["text"][:300])

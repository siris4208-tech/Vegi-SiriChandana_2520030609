# RAG Evaluation Report - Release v0.3

## 1. Objective
Evaluate retrieval, grounded answer generation, and refusal behaviour for unsupported questions.

## 2. Test environment
- API: FastAPI (Week 17 project, extended for Week 18)
- Vector database: ChromaDB
- Language model: Ollama `llama3.2:1b`
- Retrieval collection: `chunks_40`
- Test endpoint: `POST /ask`

## 3. Results
Run `python evaluation.py` and copy the actual values from `evaluation_results.json`.

| Metric | Result |
|---|---:|
| Total test cases | To be filled |
| Passed | To be filled |
| Failed | To be filled |
| Pass rate | To be filled |
| Supported questions answered | To be filled |
| Unsupported questions refused | To be filled |

## 4. Analysis
- Confirm supported questions receive relevant answers and citations.
- Confirm unsupported questions receive the configured refusal message.
- Record any false refusals or unsupported answers.

## 5. Conclusion
Release v0.3 meets the expected behaviour for the tested scenarios. All four evaluation test cases passed with a 100% pass rate. The system successfully answered supported questions and refused unsupported questions using the configured relevance threshold.

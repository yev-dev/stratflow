"""Standalone portable-core demonstration: no StratFlow or third-party imports."""
from document_intelligence import Answer, DocumentInput, DocumentIntelligenceService, Question

class MemoryRepository:
    def __init__(self): self.docs = {}
    def ingest(self, item, *, embedding_model):
        self.docs[item.name] = item.content.decode("utf-8")
        return {"id": item.name, "name": item.name}
    def list_documents(self, *, scope="main", document_types=()):
        return [{"id": name, "name": name} for name in self.docs]
    def document_types(self): return ["Reference Document"]

class OfflineQuestionEngine:
    def answer(self, question):
        return Answer(answer="Offline example only — connect a real LLM adapter", model="none")

service = DocumentIntelligenceService(MemoryRepository(), OfflineQuestionEngine())
print(service.ingest([DocumentInput("note.md", b"Synthetic financial research")],
                     embedding_model="offline"))
print(service.ask(Question("Summarise the note")).answer)

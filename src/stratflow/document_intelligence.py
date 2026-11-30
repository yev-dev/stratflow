"""Public StratFlow Python library API for Document Intelligence.

This compatibility facade exposes the portable component and the StratFlow
composition root from a single predictable import path. It performs no model
calls or database writes on import.

Example::

    from stratflow.document_intelligence import create_document_intelligence, DocumentInput
    from stratflow.config import load_app_config
    svc = create_document_intelligence(load_app_config())
    print(svc.list_documents(scope="main"))

Other hosts can install only ``plugins/document_intelligence`` and implement
its repository, LLM and report ports without importing StratFlow.
"""
from document_intelligence import (Answer, DocumentInput, DocumentIntelligenceService,
                                   Evidence, Question)
from stratflow.integrations.document_intelligence import create_document_intelligence

__all__ = ["Answer", "DocumentInput", "DocumentIntelligenceService", "Evidence",
           "Question", "create_document_intelligence"]

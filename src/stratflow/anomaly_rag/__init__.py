"""Prompt-controlled, numerically calibrated time-series anomaly retrieval."""

from .instructions import (
                           AnomalyInstruction,
                           InstructionTemplate,
                           format_instruction_block,
                           load_instruction_library,
                           parse_instruction_block,
)
from .proxies import ProxyAnomalyRAGProcessor, generate_equity_proxy_case
from .workflow import AnomalyRAGProcessor, AnomalyRAGReport, create_anomaly_rag_processor

__all__ = [
                           "AnomalyInstruction",
                           "AnomalyRAGProcessor",
                           "AnomalyRAGReport",
                           "InstructionTemplate",
                           "ProxyAnomalyRAGProcessor",
                           "create_anomaly_rag_processor",
                           "format_instruction_block",
                           "generate_equity_proxy_case",
                           "load_instruction_library",
                           "parse_instruction_block",
]

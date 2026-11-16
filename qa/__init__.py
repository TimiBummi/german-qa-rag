"""Shared RAG components: swappable embedders, vector stores and generators.

Heavy dependencies (torch, sentence-transformers, chromadb, openai) are imported
lazily inside the classes that need them, so the Azure service image can use
this package without installing torch.
"""

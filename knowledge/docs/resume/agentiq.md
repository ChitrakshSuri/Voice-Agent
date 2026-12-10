---
title: AgentIQ (Prismberry Technologies)
kind: project
source: resume: Chitraksh Suri Resume.pdf
---
# AgentIQ

AgentIQ is an enterprise Gen AI agent platform that Chitraksh built at Prismberry Technologies, where he has worked as a Software Engineer (Gen AI / Backend) since February 2026. Its purpose is natural-language querying of production databases. It is built with FastAPI, PostgreSQL, Redis and Milvus.

## Retrieval

AgentIQ finds the relevant parts of a database schema using hybrid retrieval that combines BM25 (keyword search), vector search and FK-graph schema retrieval.

## Agent runtime

Chitraksh architected the LangGraph agent runtime. It has three query modes: Quick, Context and Deep. It supports MCP tool calling, reranked RAG, LiteLLM and SSE streaming.

## Memory

The platform has working memory, long-term memory and episodic memory, with an LLM memory classifier. The memory layer uses Redis, PostgreSQL and Milvus.

## Platform features

He shipped Pluggy MCP connectors with OAuth, Keycloak multi-tenant RBAC, token governance, an embeddable chat SDK and a WhatsApp channel. AgentIQ is deployed on AWS EKS using Helm.

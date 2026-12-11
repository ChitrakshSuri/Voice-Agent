---
title: AgentIQ case study
kind: project
project_slug: agentiq
source: owner-approved sanitised case study (2026-12)
---
# AgentIQ: Enterprise AI Agent Platform

AgentIQ is an employer project at Prismberry Technologies. It is not a personal or open-source project.

An enterprise conversational AI platform that enables users to query databases using natural language, supported by agent orchestration, hybrid retrieval, MCP integrations and backend services.

## The problem

Getting answers out of a relational database normally means knowing its schema and writing SQL by hand. The platform lets people ask in plain language and has an AI agent find the relevant parts of the database, use controlled tools, and answer conversationally.

## High-level architecture

A Python and FastAPI backend hosts a LangGraph agent runtime. For each question the agent retrieves relevant schema context using hybrid retrieval (keyword and vector search, combined with retrieval that follows relationships between tables), then reasons over it and calls tools through MCP integrations. Answers stream to the user. The platform is multi-tenant with authentication and keeps conversational memory. PostgreSQL, Redis and a vector database provide storage, caching and similarity search; the services are containerised and run in the cloud.

## Technologies

Python, FastAPI, LangGraph, PostgreSQL, Redis, Milvus, MCP, server-sent events.

## Engineering contributions

Chitraksh worked on the platform as a software engineer. He architected its LangGraph agent runtime (three query modes, tool calling, reranked retrieval), built the hybrid schema-retrieval approach and the layered memory system, and shipped backend platform features.

## Technical challenges

Understanding a database's schema well enough to retrieve the right parts of it, keeping conversational context across turns, and generating SQL reliably.

## Outcomes

No measurable outcomes are recorded, so none are claimed. Customer names, data, internal URLs, repositories, credentials and implementation details are not shared.

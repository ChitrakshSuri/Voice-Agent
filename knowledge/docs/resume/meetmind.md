---
title: MeetMind
kind: project
source: resume: Chitraksh Suri Resume.pdf
---
# MeetMind: AI Meeting Assistant with Agentic Jira Integration

MeetMind is a personal project dated June 2026 on the resume. It uses LangGraph, FastAPI, React, PostgreSQL, GPT-4o, MeetingBaaS and Docker. The live demo is at https://meetmind-green.vercel.app and the code is at https://github.com/ChitrakshSuri/meetmind. It is deployed on Render and Vercel.

## The agent

MeetMind is an AI meeting assistant built around a 7-node LangGraph agent. The agent joins Google Meet or Zoom meetings and transcribes them. It drafts Jira tickets with LLM self-correction, then pauses for human review before anything is created. The agent's state is checkpointed in PostgreSQL.

## The backend

Chitraksh engineered an async FastAPI backend with webhook idempotency, exponential-backoff retries and conditional routing. It includes a 6-call parallel Jira metadata pipeline (REST v3 and Agile) that feeds the React review UI.

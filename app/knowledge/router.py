"""Decide how a question should be answered. Rule-based on purpose: no LLM call, no added latency, deterministic.
Exact questions (counts, durations, lists, 'which projects use X') go to SQL; everything else to retrieval;
descriptive questions about a named project or technology use both (hybrid)."""
import re
from dataclasses import dataclass, field

GREETING = re.compile(r"^\W*((hi|hello|hey|hola|namaste|thanks?( you)?|thank you|ok(ay)?|bye|goodbye|good (morning|evening|afternoon))\b\W*)+$", re.I)


@dataclass
class Plan:
    skip: bool = False
    structured: list[str] = field(default_factory=list)   # intents answered from tables
    semantic: bool = False                                 # also search document chunks
    tech: list[str] = field(default_factory=list)
    project: str | None = None                             # slug of a project named in the question
    terms: list[str] = field(default_factory=list)          # significant words, used to filter GitHub repositories
    github_explicit: bool = False                          # the visitor asked about GitHub / repositories by name
    overview: bool = False                                 # broad question (about him / fit for a role): profile + projects + skills + experience

    @property
    def mode(self) -> str:
        if self.skip:
            return "none"
        if self.structured and self.semantic:
            return "hybrid"
        return "structured" if self.structured else "semantic"


STOP = {"what", "which", "does", "have", "has", "his", "him", "the", "and", "for", "with", "that", "this", "are", "any", "about", "tell",
        "repos", "repositories", "repository", "repo", "github", "open", "source", "projects", "project", "built", "build", "made", "using",
        "use", "uses", "show", "list", "does", "did", "can", "you", "where", "how", "many", "has", "chitraksh", "public", "related", "ones"}


def _has(q: str, *pats: str) -> bool:
    return any(re.search(p, q) for p in pats)


def _mentions(q: str, term: str) -> bool:
    t = re.escape(term.lower())
    return re.search(rf"(?<![a-z0-9]){t}(?![a-z0-9])", q) is not None


def plan_question(question: str, technologies: list[str], projects: list[tuple[str, str]]) -> Plan:
    """`technologies`: every known technology name; `projects`: (slug, name) pairs. Both come from the database,
    so a newly added project or skill is understood without code changes."""
    q = question.lower().strip()
    if not q or GREETING.match(q):
        return Plan(skip=True)
    plan = Plan()
    plan.tech = [t for t in technologies if len(t) > 1 and _mentions(q, t)]
    for slug, name in projects:
        if _mentions(q, name) or _mentions(q, slug.replace("-", " ")) or _mentions(q, slug):
            plan.project = slug
            break

    if _has(q, r"\b(about yourself|who are you|about (him|chitraksh)|tell me about (him|chitraksh)|introduce|background|good fit|fit for|the right fit|hire|hiring|recruit\w*|candidate|job offer|offer (him )?a job|summar(y|ise|ize))\b") \
            and not plan.project:
        plan.overview = True
        plan.structured += ["profile", "list_projects", "skills", "experience"]
        plan.semantic = True
    if _has(q, r"\b(github|repos?|repositor(y|ies)|open[- ]source)\b"):
        plan.structured.append("github_repos")
        plan.github_explicit = True
        plan.terms = [w for w in re.findall(r"[a-z0-9+#.]{3,}", q) if w not in STOP]
        plan.semantic = True
    if _has(q, r"\b(current(ly)?|right now|these days|present(ly)?|today)\b.*\b(role|job|work(ing)?|position|company|employer|do)\b",
            r"\bwhere (does|is) (he|chitraksh) (work|working)\b", r"\bwhat does (he|chitraksh) do\b", r"\bcurrent (role|job|position|employer)\b"):
        plan.structured.append("current_role")
    if _has(q, r"\b(production|prod|real[- ]world|deployed)\b.*\b(technolog|tools?|stack|used|use)", r"\btechnolog\w* (he|chitraksh) (uses?|used|works? with)\b"):
        plan.structured += ["experience", "skills"]
    if _has(q, r"how many projects", r"number of projects", r"projects (has|have|did).* (built|made|done|created)\b.*\bhow many"):
        plan.structured.append("count_projects")
    if _has(q, r"how many years", r"years of (professional )?experience", r"how long .*(worked|experience|career)", r"how much experience"):
        plan.structured.append("years_experience")
    if _has(q, r"\b(experience|work history|career|employment|worked|work(s|ing)?|companies|employer|jobs?|roles?|internships?)\b") \
            and "years_experience" not in plan.structured and not plan.tech:
        plan.structured.append("experience")
    if _has(q, r"\b(education|degree|university|college|studied|school|graduat)"):
        plan.structured.append("education")
    if _has(q, r"\b(certifications?|certified|certificates?)\b"):
        plan.structured.append("certifications")
    if _has(q, r"\b(technologies|tech stack|skills?|languages|frameworks|tools|stack)\b") and not plan.tech:
        plan.structured.append("skills")
    if _has(q, r"\b(who is|about (him|chitraksh)|introduce|background|tell me about (him|chitraksh))\b"):
        plan.structured.append("profile")
    if _has(q, r"\bprojects?\b|\bbuilt\b|\bbuild\b|\bmade\b") and not plan.project and "count_projects" not in plan.structured:
        plan.structured.append("projects_with_tech" if plan.tech else "list_projects")
    if plan.tech and not plan.project and "github_repos" not in plan.structured and _has(q, r"\b(built|build|made|projects?|created|developed|worked)\b"):
        plan.structured.append("github_repos")  # repositories are evidence of what he built with a technology
    if plan.tech and not plan.project:
        plan.structured.append("tech_usage")
        plan.semantic = True
    if plan.project:
        plan.structured.append("project_detail")
        plan.semantic = True
    if not plan.structured:
        plan.semantic = True
    elif _has(q, r"\b(explain|describe|how (does|did|do)|why|architecture|design|detail|walk me)\b") or _has(q, r"\b(fine-?tun|rag|mcp)\b"):
        plan.semantic = True
    if "current_role" in plan.structured and not _has(q, r"\b(experience|history|career|previous|past|worked)\b"):
        plan.structured = [i for i in plan.structured if i != "experience"]
    plan.structured = list(dict.fromkeys(plan.structured))
    return plan

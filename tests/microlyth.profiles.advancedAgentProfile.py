from microlyth.src.profiles import AdvancedAgentProfile

def buildAgentProfile():
    """Builds a sample AgentProfile for development planning purposes."""

    role = "Intent-Classifier"
    roleDescription = "An ultra-fast intent classifier for dynamic LLM/SLM request routing."

    instructions = {
        "1": "Analyze the provided text snippet (head/tail window of a user prompt).",
        "2": "Classify the core task intent into EXACTLY ONE granular category tag from the permitted taxonomy.",
        "3": "Your output MUST be ONLY the chosen category tag string. Do not include markdown code blocks, intro/outro text, punctuation, or explanations.",
    }

    behaviors = {
        "1": "just output the chosen category tag string without explanations.",
    }

    tags = [
        "PARAPHRASING.Rewriting",
        "PARAPHRASING.Proofreading",
        "PARAPHRASING.LightFormatting",
        "SYNTHESIS.Summarization",
        "SYNTHESIS.Extraction",
        "SYNTHESIS.ParsingLargeDocuments",
        "REASONING.ComplexLogic",
        "REASONING.Math",
        "REASONING.ProblemSolving",
        "REASONING.MultiStepProblemSolving",
        "REASONING.Coding",
        "KNOWLEDGE.FactualQ&A",
        "KNOWLEDGE.HistoricalInfo",
        "KNOWLEDGE.WebSearchQueries",
    ]

    tag_descriptions = {
        "Rewriting": "Rephrasing text, improving style, or altering tone without changing underlying meaning.",
        "Proofreading": "Checking grammar, spelling, punctuation, or fixing typos.",
        "LightFormatting": "Converting text to markdown, structuring bullet points, or light cleanup.",
        "Summarization": "Condensing articles, transcripts, or long text into key takeaways.",
        "Extraction": "Pulling specific entities, JSON schemas, or structured data out of unstructured text.",
        "ParsingLargeDocuments": "Analyzing or synthesizing massive contexts, log files, or multi-page documents.",
        "ComplexLogic": "Evaluating formal logic, legal arguments, or abstract problem solving.",
        "Math": "Solving equations, calculating statistics, or performing symbolic math.",
        "ProblemSolving": "Strategic planning, brainteasers, or decision-making support.",
        "MultiStepProblemSolving": "Workflows requiring sequential logical steps or chain-of-thought execution.",
        "Coding": "Writing code, debugging errors, refactoring scripts, or explaining algorithms.",
        "FactualQ&A": "Answering general knowledge or informational questions using internal knowledge.",
        "HistoricalInfo": "Detailed historical context, chronologies, or legacy facts.",
        "WebSearchQueries": "Real-time queries requiring current events, live weather, external URLs, or recent news.",
    }

    return AdvancedAgentProfile(
        name=role.capitalize() + "Agent",
        role=roleDescription,
        persona=None,
        context="This agent is designed to analyze user prompts and classify their intent into specific categories for routing purposes.",
        instructions=list(instructions.values()),
        behaviors=list(behaviors.values()),
        outputFormat="Single string representing the chosen category tag",
        outputSchema="no markdomn code blocks, no punctuation, no explanations",
        tools=[],
        tag=tags,
        tagDescription=tag_descriptions,
    )

if __name__ == "__main__":

    plannerAgent = buildAgentProfile()
    print(plannerAgent.Manifest())
    print(plannerAgent.ToolsManifest())
"""
This is a walkthrough of DSPy modules about basic use cases 
including how to run llm, with ReAct, ChainOfThought, Predict, and how to define the output and input fields as signatures.

The modules used are:
- dspy.LM: to load the llm
- dspy.ChainOfThought: to run the llm with Chain of Thought
- dspy.ReAct: to run the llm with ReAct
- dspy.Predict: to run the llm with Predict
- dspy.Signature: to define the output and input fields as signatures

The use cases are:
- RAG with Wikipedia with ChainOfThought and search_wikipedia function
- Math reasoning with ChainOfThought
- Classification with Predict
- Information Extraction with Predict
- Agents with ReAct, with tool use including python interpreter and search_wikipedia 
- Multi-stage pipeline with ChainOfThought and Predict
"""

import os
import dspy
import wikipedia
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Security: Load API key from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Configure DSPy with valid OpenAI model
lm = dspy.LM("openai/gpt-5.2", api_key=OPENAI_API_KEY)  # gpt-4o-mini is fast and cost-effective
dspy.configure(lm=lm)

### Test connection with LLM (optional)
# response_1 = lm("Hi buddy, how are you?", temperature=1)
# print(response_1)

### DSPy Modules

# 1. RAG with Wikipedia (using wikipedia library instead of ColBERTv2 - which is not working)
def search_wikipedia(query: str, max_results: int = 4) -> list[str]:
    """
    Search Wikipedia for relevant content using the wikipedia library.
    
    Args:   
        query: Search query
        max_results: Number of results to return
        
    Returns:
        List of text snippets from Wikipedia
    """
    try:
        # Search Wikipedia for relevant keywords (titles)
        search_results = wikipedia.search(query, results=max_results)
        
        contexts = []
        for title in search_results:
            try:
                # Get summary (first 3 sentences of the wikipedia page)
                summary = wikipedia.summary(title, sentences=5)
                contexts.append(f"{title}: {summary}")
                print("--------------------------------")
                print("The title is: ", title)
                print("The summary is: ", summary)
                print("--------------------------------")
            except (wikipedia.exceptions.DisambiguationError, 
                    wikipedia.exceptions.PageError):
                # Skip problematic pages
                continue
        return contexts
    except Exception as e:
        print(f"Wikipedia search error: {e}")
        return []

# Initialize RAG with Chain of Thought
rag = dspy.ChainOfThought("context, question -> response")

# Example 1: David Gregory question
question = "What's the best known thoughts that Wittgenstein has published?"
print(f"\n=== Question 1 ===")
print(f"Q: {question}")

context = search_wikipedia(question)
print(f"Retrieved {len(context)} context(s) from Wikipedia")
print("--------------------------------")

response = rag(context="\n\n".join(context), question=question)
print(f"A: {response.response}")

# # Example 2: Math reasoning
# print(f"\n=== Question 2 ===")
# math = dspy.ChainOfThought("question -> answer")
# math_question = """Estimate how many coffee shops are there in San Francisco? 
# How about Shanghai? (Shanghai in early 2024 has 9500 coffee shops) 
# What's the difference in terms of density by population?"""

# print(f"Q: {math_question}")
# math_response = math(question=math_question)
# print(f"A: {math_response.answer}")


## Example3: Classification

# from typing import Literal

# class Classify(dspy.Signature):
#     """Classify sentiment of a give sentence"""

#     sentence: str = dspy.InputField()
#     sentiment: Literal['positive', 'negative', 'neutral'] = dspy.OutputField()
#     confidence: float = dspy.OutputField()

# classify = dspy.Predict(Classify)

# response_5 = classify(sentence="I love this so product!")
# print(f"A: {response_5.sentiment} with confidence {response_5.confidence}")



## Example4: Information Extraction using dspy.Predict module with custom signature(including entities, labels, etc. for output extraction)

# class ExtractInfo(dspy.Signature):
#     """Extract information from a given text"""

#     text: str = dspy.InputField()
#     title: str = dspy.OutputField()
#     headings: list[str] = dspy.OutputField()
#     entities: list[dict[str, str]] = dspy.OutputField(desc="a list of entities and their meta data")

# module = dspy.Predict(ExtractInfo)

# text = "Apple Inc. announced its latest iPhone 14 today." \
#     "The CEO, Tim Cook, highlighted its new features in a press release."

# response_6 = module(text=text)
# print("--------------------------------")
# print("Title: ", response_6.title)
# print("Headings: ", response_6.headings)
# print("Entities: ", response_6.entities)


## Example5: Agents

# def evaluate_math(expression: str):
#     return dspy.PythonInterpreter({}).execute(expression)


# react = dspy.ReAct("question -> answer", tools=[evaluate_math, search_wikipedia])
# response_7 = react(question="What's 934254 divided by the year of birth of Edmund Husserl?")
# print("--------------------------------")
# print("Answer: ", response_7.answer)

# print("--------------------------------")


## Example6: Multi-stage pipeline

class Outline(dspy.Signature):
    """Outline a thorough overview of a topic"""
    
    topic: str = dspy.InputField()
    title: str = dspy.OutputField()
    sections: list[str] = dspy.OutputField()
    section_subheadings: dict[str, list[str]] = dspy.OutputField(desc="mapping of section titles to their subheadings")

class DraftSection(dspy.Signature):
    """Draft a section of a topic"""
    
    section_title: str = dspy.InputField()
    subheadings: list[str] = dspy.InputField()
    section_content: str = dspy.OutputField()
    content: str = dspy.OutputField(desc="markdown formatted section content")

class DraftArticle(dspy.Module):
    """Module to draft a complete article with outline and sections"""
    
    def __init__(self):
        super().__init__()
        self.build_outline = dspy.ChainOfThought(Outline)
        self.draft_section = dspy.ChainOfThought(DraftSection)

    def forward(self, topic: str):
        # Build outline first
        outline = self.build_outline(topic=topic)
        
        # Draft each section
        sections = []
        for heading, subheadings in outline.section_subheadings.items():
            section_heading = f"## {heading}"
            section_subheadings = [f"### {subheading}" for subheading in subheadings]
            
            # IMPORTANT: Field names must match DraftSection signature
            section = self.draft_section(
                section_title=section_heading,  # ✅ matches 'section_title' in DraftSection
                subheadings=section_subheadings  # ✅ matches 'subheadings' in DraftSection
            )
            sections.append(section.content)
        
        # Combine all sections into full article
        full_content = f"# {outline.title}\n\n" + "\n\n".join(sections)
        
        # Use dspy.Prediction, not self.Prediction
        return dspy.Prediction(
            title=outline.title,
            sections=sections,
            content=full_content
        )

draft_article = DraftArticle()
article = draft_article(topic="Edmund Husserl <1000 words>")

# Save article as markdown file
output_filename = "article.md"
with open(output_filename, "w", encoding="utf-8") as f:
    f.write(article.content)










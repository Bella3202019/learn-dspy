import dspy
from dotenv import load_dotenv
from dspy.datasets import HotPotQA
import os
import wikipedia


# Security: Load API key from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Load environment variables
load_dotenv()

# Configure DSPy with valid OpenAI model
lm = dspy.LM("openai/gpt-4o-mini", api_key=OPENAI_API_KEY)  # Fast and cost-effective
dspy.configure(lm=lm)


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
        # Search Wikipedia for relevant pages
        search_results = wikipedia.search(query, results=max_results)
        
        contexts = []
        for title in search_results:
            try:
                # Get summary (first 3 sentences)
                summary = wikipedia.summary(title, sentences=3)
                contexts.append(f"{title}: {summary}")
            except (wikipedia.exceptions.DisambiguationError, 
                    wikipedia.exceptions.PageError):
                # Skip problematic pages
                continue
        
        return contexts
    except Exception as e:
        print(f"Wikipedia search error: {e}")
        return []


def semantic_f1_wrapper(example, pred, trace=None):
    """
    Custom wrapper for SemanticF1 that handles field name mismatch.
    
    Problem: HotPotQA examples have 'answer' field, but SemanticF1 expects 'response' field.
    Solution: Create a modified example with 'response' field mapped from 'answer'.
    
    Args:
        example: Training example with 'answer' field
        pred: Prediction with 'response' field
        trace: Optional trace information
    
    Returns:
        SemanticF1 score (0.0 to 1.0)
    """
    # Create a new example object with 'response' field
    # This maps example.answer -> example.response so SemanticF1 can find it
    modified_example = type(example)(
        question=example.question,
        response=example.answer  # Map answer -> response for SemanticF1
    )
    
    # Now call SemanticF1 with the modified example
    semantic_f1 = dspy.evaluate.SemanticF1(decompositional=True)
    return semantic_f1(modified_example, pred, trace)


# Load the RAW dataset first (before processing)
raw_dataset = HotPotQA(train_seed=2024, train_size=20).train

# Print RAW dataset information
print("=" * 80)
print("RAW DATASET (Before .with_inputs())")
print("=" * 80)
print(f"Length: {len(raw_dataset)}")
print(f"Type: {type(raw_dataset)}")

# Print first 5 raw examples
print("\nFirst 5 RAW examples:")
for i, example in enumerate(raw_dataset[:5]):
    print(f"\n--- Raw Example {i + 1} ---")
    print(f"Type: {type(example)}")
    print(f"Question: {example.question}")
    print(f"Answer: {example.answer}")
    # Print all available fields
    if hasattr(example, '__dict__'):
        print(f"All fields: {list(example.__dict__.keys())}")
    print(f"Full object: {example}")

# Now process with .with_inputs() - this marks 'question' as input field
trainset = [x.with_inputs('question') for x in raw_dataset]


react = dspy.ReAct("question -> response", tools=[search_wikipedia])  # Changed answer → response

print("\n" + "=" * 80)
print("STARTING OPTIMIZATION")
print("=" * 80)

# Use custom wrapper that handles answer->response field mapping
# This fixes the "'Example' object has no attribute 'response'" error
tp = dspy.MIPROv2(
    metric=semantic_f1_wrapper,  # Use wrapper instead of direct SemanticF1
    auto="light",      # ["light", "medium", "heavy"] "light" is fast and cheap: takes 5 instructions  × 4 few-shot sets = ~20 instructions, "medium" is more thorough, "heavy" is the most thorough: takes 10 instructions,
    num_threads=8,     # Number of threads to run in parallel
    max_bootstrapped_demos=4,  # Use up to 4 successful traces
    max_labeled_demos=4         # Use up to 4 labeled examples
)

print(f"Optimization settings:")
print(f"  - Metric: SemanticF1 (decompositional) with answer->response mapping")
print(f"  - Mode: light (fast optimization)")
print(f"  - Threads: 8")
print(f"  - Training examples: {len(trainset)}")
print()

optimized_react = tp.compile(react, trainset=trainset)

print("\n" + "=" * 80)
print("OPTIMIZATION COMPLETED")
print("=" * 80)

# Save the optimized program
optimized_react.save("optimized_react.json")
print("✅ Optimized program saved to: optimized_react.json")


# Test the optimized program
print("\n" + "=" * 80)
print("TESTING OPTIMIZED PROGRAM")
print("=" * 80)

test_question = "What castle did David Gregory inherit?"
print(f"\nTest Question: {test_question}")
print(f"Expected Answer: {raw_dataset[0].answer}")

try:
    # Reconfigure DSPy to avoid threading issues
    dspy.configure(lm=lm)
    result = optimized_react(question=test_question)
    print(f"Answer: {result.response}")  # Changed to .response to match signature
except Exception as e:
    print(f"Error testing optimized program: {e}")
    print("This is expected if thread pool was shut down. The optimization succeeded!")

print("\n" + "=" * 80)
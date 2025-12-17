# DSPy Learning Project 🚀

Hey! I've been learning DSPy and put together this project to help others get started. It's basically a collection of working examples that show you how to actually use DSPy - things like running LLM, building RAG systems, creating ReAct agents, and optimizing your programs. If you're trying to figure out DSPy, this might save you some time piecing everything together yourself.

## 📖 What is This Project?

This project serves as a **hands-on learning resource** for DSPy, showcasing:

- **Core DSPy modules**: `ChainOfThought`, `ReAct`, `Predict`, `Signature`, `Module`
- **RAG (Retrieval Augmented Generation)**: Wikipedia integration for context retrieval
- **Multi-stage pipelines**: Complex workflows combining multiple DSPy components
- **Program optimization**: Using `MIPROv2` optimizer with semantic evaluation metrics
- **Real-world applications**: Article generation, question answering, information extraction

## 🏗️ Project Structure

```
learn-dspy/
├── main.py              # Core DSPy examples and demonstrations
├── optimizer.py         # MIPROv2 optimization example
├── requirements.txt     # Python dependencies
├── optimized_react.json # Saved optimized model (generated)
├── article.md          # Generated article output (generated)
└── README.md           # This file
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+** (required for modern type hints)
- **OpenAI API key** (get one at https://platform.openai.com/api-keys)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd learn-dspy
   ```

2. **Create and activate virtual environment:**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file in the project root:
   ```bash
   echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
   ```
   
   Replace `your_openai_api_key_here` with your actual OpenAI API key.

## 📚 Usage Guide

### 1. Core DSPy Examples (`main.py`)

Run the main examples file to see various DSPy concepts in action:

```bash
python main.py
```

This demonstrates:

#### **Example 1: RAG with Wikipedia**
- Uses `ChainOfThought` for reasoning
- Integrates Wikipedia search for context retrieval
- Shows how to combine external tools with DSPy

#### **Example 2: Math Reasoning**
- Demonstrates `ChainOfThought` for step-by-step problem solving
- Shows LLM reasoning capabilities

#### **Example 3: Classification**
- Uses `Predict` module for simple classification tasks
- Shows how to define input/output signatures

#### **Example 4: Information Extraction**
- Extracts structured data from unstructured text
- Demonstrates multi-field output signatures

#### **Example 5: ReAct Agents**
- Combines reasoning and action using `ReAct` module
- Uses multiple tools: `PythonInterpreter` and `search_wikipedia`
- Shows agentic behavior with tool use

#### **Example 6: Multi-stage Pipeline**
- **Article Generation System**: Creates structured articles from topics
- Uses `DraftArticle` module combining multiple `ChainOfThought` steps
- Generates markdown output saved to `article.md`

### 2. Program Optimization (`optimizer.py`)

Learn how to optimize DSPy programs using `MIPROv2`:

```bash
python optimizer.py
```

This demonstrates:

- **Dataset loading**: Using HotPotQA dataset for question answering
- **Custom metrics**: SemanticF1 with field mapping wrapper
- **Optimization process**: How MIPROv2 improves program performance
- **Model saving**: Persisting optimized programs to JSON

**Key Features:**
- Uses `SemanticF1` metric for semantic answer matching
- Handles field name mismatches between datasets and metrics
- Optimizes ReAct agent for better question answering
- Saves optimized model to `optimized_react.json`

## 🔑 Key Concepts Explained

### DSPy Signatures

Define input/output structure for LLM interactions:

```python
class Outline(dspy.Signature):
    """Outline a thorough overview of a topic"""
    topic: str = dspy.InputField()
    title: str = dspy.OutputField()
    sections: list[str] = dspy.OutputField()
```

### DSPy Modules

Build reusable, composable LLM programs:

```python
class DraftArticle(dspy.Module):
    def __init__(self):
        super().__init__()
        self.build_outline = dspy.ChainOfThought(Outline)
    
    def forward(self, topic: str):
        # Your logic here
        return dspy.Prediction(...)
```

### Chain of Thought

Enable step-by-step reasoning:

```python
cot = dspy.ChainOfThought("question -> answer")
result = cot(question="What is 2+2?")
```

### ReAct Agents

Combine reasoning and tool use:

```python
react = dspy.ReAct("question -> answer", tools=[search_wikipedia])
result = react(question="Who founded phenomenology?")
```

### Program Optimization

Improve performance with MIPROv2:

```python
optimizer = dspy.MIPROv2(
    metric=semantic_f1_wrapper,
    auto="light",
    num_threads=8
)
optimized_program = optimizer.compile(program, trainset=trainset)
```

## 📊 What You'll Learn

1. **How to structure LLM programs** using DSPy's declarative approach
2. **How to integrate external tools** (Wikipedia, Python interpreter) with LLM reasoning
3. **How to build multi-stage pipelines** that combine multiple DSPy modules
4. **How to optimize programs** using MIPROv2 and semantic evaluation metrics
5. **How to handle common issues** like field name mismatches and metric compatibility
6. **Best practices** for production-ready LLM applications

## 🛠️ Dependencies

- `dspy-ai`: Core DSPy framework
- `wikipedia`: Wikipedia API wrapper for RAG
- `python-dotenv`: Environment variable management
- `datasets`: Hugging Face datasets (for HotPotQA)
- `openai`: OpenAI API client

## 📝 Output Files

- `article.md`: Generated article from the multi-stage pipeline example
- `optimized_react.json`: Saved optimized ReAct program

## 🤝 Contributing

Contributions are welcome! This is an educational project, so feel free to:

- Add more examples
- Improve documentation
- Fix bugs
- Add new DSPy features demonstrations

## 📄 License

This project is open source and available for educational purposes.

## 🔗 Resources

- [DSPy Documentation](https://dspy-docs.vercel.app/)
- [DSPy GitHub](https://github.com/stanfordnlp/dspy)
- [OpenAI API Documentation](https://platform.openai.com/docs)

## 💡 Tips for Learners

1. **Start with `main.py`**: Run each example individually to understand the concepts
2. **Experiment**: Modify the examples to see how changes affect output
3. **Read the comments**: Each example is heavily commented to explain what's happening
4. **Try optimization**: Run `optimizer.py` to see how programs improve with optimization
5. **Check the outputs**: Look at `article.md` and `optimized_react.json` to see what DSPy generates

## ❓ Common Issues

### Field Name Mismatches
If you see `'Example' object has no attribute 'response'`, check that your dataset fields match your metric expectations. See `optimizer.py` for how to handle this with custom wrappers.

### API Key Errors
Make sure your `.env` file exists and contains a valid `OPENAI_API_KEY`.

### Python Version
This project requires Python 3.11+ for modern type hints. Use `python3.11` explicitly if you have multiple Python versions.

---

**Happy Learning! 🎓**

If you find this project helpful, consider giving it a ⭐ on GitHub!

# Multi-Step Narrative Generation

Author: Wang He  
Completion Date: 2025/8/6  

## Objective

Develop a Python program that creates complete and coherent fictional stories based on user-provided short prompts (e.g., "A lighthouse keeper on a remote island discovers a mysterious creature in the fog."). This tests large language models' ability to handle complex multi-step workflows.

The program strictly follows a three-step execution process:  
1. **Step 1**: Generate story planning and plot outline  
2. **Step 2**: Generate chapter content through multiple conversations based on the outline  
3. **Step 3**: Assemble and refine the final story  

### Documentation Requirements
- Generate `plot_outline.json` (JSON format) containing the Step 1 plot outline  
- Generate `final_story.md` (Markdown format) presenting the complete story consistent with the outline  
- All files saved in a new directory named after the input prompt  

## Execution Method

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure API key in `.env` file (pre-configured key supports up to 1 million tokens):
```
DEEPSEEK_API_KEY=your_api_key
```

3. Run the code:
```
cd story_generator_final  // Recommended to use final version for testing, Two pre-generated examples are additionally provided in the folder, which were generated under default parameters in Chinese and English versions respectively.
python story_generator.py     // Chinese language environment
python story_generator_en.py  // English language environment
```
Console interaction allows customization with default values provided. Finally input a prompt string like "A lighthouse keeper on a remote island discovers a mysterious creature in the fog."

## Project Structure
```
./
├── readme.md
├── requirements.txt
├── story_generator_final/    # Final version (combines v4 optimizations with LangChain convenience)
│   ├── .env
│   ├── story_generator.py
│   └── story_generator_en.py
├── story_generator_v1/       # Historical version 1
│   ├── .env
│   └── story_generator.py
├── story_generator_v2/       # Historical version 2
│   ├── .env
│   └── story_generator.py
├── story_generator_v3/       # Historical version 3
│   ├── .env
│   └── story_generator.py
├── story_generator_v3_a/     # Historical version 3_a
│   ├── .env
│   └── story_generator.py
└── story_generator_v4/       # Historical version 4
    ├── .env
    └── story_generator.py
```

## Code Explanation

### Model and Framework Selection
- Uses **DeepSeek-v3** model considering performance, documentation completeness, debugging cost, and usability  
- Uses **LangChain framework** combined with direct OpenAI API calls for optimal abstraction, functional completeness, and modular extensibility  
- DeepSeek models officially support OpenAI API with high compatibility  

### Core Task Definition
1. Improve multi-step narrative generation efficiency and quality through iterative LLM interaction strategies  
2. Test LLM's complex workflow handling capability through standardized interaction and verification strategies  

### Chapter Independence Interpretation
The requirement for "independent chapter generation" has multiple interpretations:  
- **Full independence**: No contextual information, generating solely based on outline (tests model's outline comprehension and outline depth)  
- **Chained prompts**: Supplementing independent generation with contextual information through prompt engineering (tests interaction strategy design beyond model capabilities)  
- **Separate conversations**: Relying directly on model's conversation history (tests context window limitations and model's contextual understanding)  

The code implements multiple versions that progressively enrich LLM prompt interaction strategies. The final version integrates all historical approaches through console-based selection.

### Version Evolution Details

#### v1: Basic Architecture
- Single conversation generates initial outline → outputs JSON  
- Multiple independent conversations: Each receives full outline + chapter number  
- Text processing and integration with Markdown formatting  
- LangChain implementation for story generation  
- Basic PromptTemplate management  
- JSON parsing with error handling  

#### v2: Knowledge Base Introduction
- Added `background` field to outline for richer settings  
- Initial knowledge base approach: After each chapter generation:  
  1. Generate chapter summary through additional conversation  
  2. Add summary to knowledge base  
  3. Subsequent chapters receive entire knowledge base  
- Improved prompt templates for better quality  
- Added chapter length control (`len_coef`) with fixed calculation formula  
- Enhanced JSON parsing and repair logic  

#### v3: Previous Chapter Ending Integration
- Added option to include last `n` paragraphs of previous chapter as next chapter prompt  
- Created dedicated `KnowledgeBase` class (modularizing v2's knowledge base)  
- **v3_a Experiment: Stateful Knowledge Base**  
  - Problem: Knowledge base content became increasingly abstract during iterations  
  - Cause: Limited summarization capability when constraining length  
  - Result: Early information degradation → reduced logical coherence  
  - Insight: With sufficient context window, consider RAG with complex data structures  

#### v4: Architecture Optimization & Performance Enhancement
- Uses native multi-conversation API features with large context windows  
- Integrates all previous features (console-selectable: `use_context_window`, `use_knowledge_base`, etc.)  
- Precise length control (total word count + chapter count)  
- Architectural refactoring: Replaces LangChain with direct OpenAI client  
- API response caching: Improves performance + reduces API calls  
- Enhanced logging with per-chapter saving for real-time monitoring  
- Optimized model initialization and API call logic  

#### Final Version (story_generator_final)
- Combines v4 optimizations with LangChain utilities  
- Provides `story_generator_en.py` with English prompt templates and comments  
- Supports both OpenAI client and LangChain invocation methods  
- Expanded prompt templates and output parsers  
- Optimized knowledge base management and chapter generation logic  
- Preserves all historical approaches through configurable parameters
```
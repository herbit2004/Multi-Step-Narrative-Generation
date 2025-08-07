import os
import json
import re
import time
from openai import OpenAI
from dotenv import load_dotenv
import uuid
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

class KnowledgeBase:
    def __init__(self):
        self.background = ""
        self.characters = {}
        self.settings = {}
        self.events = {}
        self.foreshadowings = {}
        self.chapter_summaries = {}

    def initialize_from_outline(self, outline):
        self.background = outline.get('background', '')

    def get_relevant_knowledge(self, query):
        """Get knowledge base content relevant to the query"""
        knowledge = []
        if self.background:
            knowledge.append(f"Story Background: {self.background}")
        if self.characters:
            knowledge.append(f"Character Information: {json.dumps(self.characters, ensure_ascii=False)}")
        if self.settings:
            knowledge.append(f"Setting Details: {json.dumps(self.settings, ensure_ascii=False)}")
        if self.chapter_summaries:
            knowledge.append(f"Chapter Summaries: {json.dumps(self.chapter_summaries, ensure_ascii=False)}")
        return "\n\n".join(knowledge)

    def update_from_chapter(self, chapter_content, chapter_index):
        """Update knowledge base from chapter content"""
        # Check if chapter_content is AIMessage object
        if hasattr(chapter_content, 'content'):
            chapter_content = chapter_content.content
        self.chapter_summaries[str(chapter_index)] = chapter_content

class StoryGenerator:
    def __init__(self, model_name="deepseek-chat", temperature=0.7):
        self.initialize_model(model_name, temperature)
        self.knowledge_base = KnowledgeBase()
        self.ending_paragraphs = 1  # Default ending paragraphs
        self.use_context_window = False  # Use model context window
        self.use_knowledge_base = True  # Use knowledge base
        self.use_previous_ending = True  # Use previous chapter ending
        self.save_logs = True  # Save logs
        self.save_chapters = True  # Save individual chapters
        self.output_dir = None
        self.conversation_history = []  # Conversation history
        self.cache = {}  # API response cache
        
        # Length control variables
        self.len_general = 5000  # Total word count
        self.len_chapter_outline = 100  # Outline words per chapter
        self.chapter_count = 6  # Estimated chapter count
        self.len_chapter_summary = 100  # Summary words per chapter

        # Initialize LangChain prompt templates
        self._init_prompt_templates()

    def initialize_model(self, model_name, temperature):
        """Initialize DeepSeek model"""
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY environment variable not found. Please set it in .env file")
        
        # Initialize OpenAI client
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1"
        )
        
        # Initialize LangChain ChatOpenAI
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com/v1"
        )
        
        self.model_name = model_name
        self.temperature = temperature
        return self.client

    def _init_prompt_templates(self):
        """Initialize LangChain prompt templates"""
        # Story outline template
        self.outline_template = PromptTemplate(
            input_variables=["background_section_length", "outline_section_length", "chapter_count", "prompt"],
            template="""
            You are a professional story writing assistant. The user will provide a story prompt, and you need to generate a detailed story outline.
            Output strictly in JSON format without any additional text. Ensure all quotes are double quotes and no trailing commas.
            
            The JSON must contain the following fields:
            - title: Story title (string)
            - background: Story background setting (string, approximately {background_section_length} words, describing the world, environment, character backgrounds, etc.)
            - chapters: A dictionary with chapter indices (strings starting from 0) as keys, and dictionaries containing title and content as values
            
            Generate approximately {chapter_count} chapters following the story structure: 
            Introduction (character and setting introduction), rising action, climax, falling action, and resolution.
            
            Example JSON format:
            {{
                "title": "Example Story",
                "background": "Detailed setting including world-building, environment, character backgrounds, etc.",
                "chapters": {{
                    "0": {{
                        "title": "The Beginning",
                        "content": "The initial events introducing main conflicts or motivations, approximately {outline_section_length} words"
                    }},
                    "1": {{
                        "title": "Conflict Development",
                        "content": "Escalating conflicts and character development, approximately {outline_section_length} words"
                    }}
                }}
            }}
            
            Story Prompt: {prompt}
            """
        )

        # Chapter generation template
        self.chapter_template = PromptTemplate(
            input_variables=["prompt", "outline", "chapter_index", "chapter_number", "chapter_title", "chapter_summary", "chapter_target_length", "previous_chapter_ending", "knowledge_info", "is_first_chapter", "is_last_chapter"],
            template="""
            You are a professional novel writing assistant. I will provide you with an outline and other reference materials. 
            Through multiple interactions, you will generate chapter content sequentially based on the chapter structure in the outline.
            Strictly follow the story outline and relevant information to generate content for the current chapter.
            Generate ONLY the chapter content. Do not add any titles, notes, or explanatory text.
            Start directly with the chapter body, maintaining content coherence.

            Story Prompt: {prompt}

            Story Outline: {outline}

            Content for the first {chapter_index} chapters has been generated based on the outline. 
            Please continue with Chapter {chapter_number}.

            Current Chapter: Chapter {chapter_number} - {chapter_title}
            Chapter Summary: {chapter_summary}
            
            {previous_chapter_ending}
            
            {knowledge_info}
            
            {is_first_chapter}
            
            {is_last_chapter}
            
            Generate approximately {chapter_target_length} words of chapter content.
            """
        )

        # Chapter summary template
        self.summary_template = PromptTemplate(
            input_variables=["len_chapter_summary", "content"],
            template="""
            Please summarize the following chapter content, including key events, new foreshadowing, character development, etc. 
            (To be used as reference for maintaining continuity and logic in subsequent writing).

            Requirements:
            1. Concise and clear, approximately {len_chapter_summary} words
            2. Highlight key points without omitting crucial information
            3. Be objective, no subjective evaluations
            4. Use Markdown format with sections: **Key Events**, **Characters Present**, **Foreshadowing**, and **Other Important Information**
            Where:
            1. **Key Events** summarize timing, location, or impact on plot
            2. **Characters Present** list all appearing characters and summarize their identities, personalities, and states (if applicable)
            3. **Foreshadowing** summarize foreshadowing introduced or resolved in this chapter (especially note information helpful for continuity like specific numbers, names, phenomena, objects, etc.)
            4. **Other Important Information** include any other important details valuable for chapter consistency not covered above (if any)

            Chapter Content:
            {content}
            """
        )

    def _call_api(self, messages, response_format=None, max_tokens=4096):
        """Call API and handle response"""
        # Generate cache key
        cache_key = str(hash(tuple((msg['role'], msg['content']) for msg in messages)))
        
        # Check cache
        if cache_key in self.cache:
            print("Using cached response")
            return self.cache[cache_key]
        
        # Call API
        try:
            params = {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": max_tokens
            }
            
            if response_format:
                params["response_format"] = response_format
            
            response = self.client.chat.completions.create(**params)
            content = response.choices[0].message.content
            
            # Update conversation history
            self.conversation_history.append({
                "role": "assistant",
                "content": content
            })
            
            # Save to cache
            self.cache[cache_key] = content
            return content
        except Exception as e:
            print(f"API call error: {e}")
            return f"[API ERROR: {str(e)}]"

    def _log_api_call(self, prompt_type, prompt_content, response_content):
        """Log API call inputs and outputs"""
        if not self.save_logs or not self.output_dir:
            return
            
        # Ensure log directory exists
        log_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        # Generate log filename
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_filename = f"{prompt_type}_{timestamp}.log"
        log_path = os.path.join(log_dir, log_filename)
        
        # Print to console
        print(f"\n{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Prompt for {prompt_type}:")
        print(f"{'='*50}")
        print(prompt_content)
        print(f"{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Response for {prompt_type}:")
        print(f"{'='*50}")
        # Handle different response types
        response_text = response_content.content if hasattr(response_content, 'content') else response_content
        print(response_text[:500] + ("..." if len(response_text) > 500 else ""))
        print(f"{'='*50}\n")
        
        # Write to file
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"============= PROMPT ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(prompt_content)
            f.write(f"\n\n============= RESPONSE ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            response_text = response_content.content if hasattr(response_content, 'content') else response_content
            f.write(response_text)

    def generate_plot_outline(self, prompt):
        """Generate story outline (using LangChain)"""
        outline_section_length = self.len_chapter_outline
        background_section_length = self.len_chapter_outline * 2
        
        # Use LangChain Expression Language (LCEL)
        output_parser = JsonOutputParser()
        chain = self.outline_template | self.llm | output_parser
        
        # Run chain
        outline = chain.invoke({
            "background_section_length": background_section_length,
            "outline_section_length": outline_section_length,
            "chapter_count": self.chapter_count,
            "prompt": prompt
        })
        
        # Log API call
        prompt_content = self.outline_template.format(
            background_section_length=background_section_length,
            outline_section_length=outline_section_length,
            chapter_count=self.chapter_count,
            prompt=prompt
        )
        self._log_api_call("story_outline", prompt_content, json.dumps(outline, ensure_ascii=False))
        
        # Validate outline
        if not self.validate_outline(outline):
            print("Outline validation failed, using fallback outline")
            return self.create_fallback_outline()
        
        return outline

    def validate_outline(self, outline):
        """Validate outline structure"""
        if not isinstance(outline, dict):
            return False
        if 'title' not in outline or not isinstance(outline['title'], str):
            return False
        if 'background' not in outline or not isinstance(outline['background'], str):
            return False
        if 'chapters' not in outline or not isinstance(outline['chapters'], dict):
            return False
        return True

    def create_fallback_outline(self):
        """Create default outline structure"""
        return {
            "title": "Untitled Story",
            "background": "World-building and environment description",
            "chapters": {
                "0": {"title": "The Beginning", "content": "Protagonist introduction and initial events"},
                "1": {"title": "Conflict Development", "content": "Escalating conflicts and character growth"},
                "2": {"title": "Climax", "content": "Story climax and turning point"},
                "3": {"title": "Resolution", "content": "Conflict resolution and story conclusion"}
            }
        }

    def generate_chapter_with_context(self, prompt, outline, chapter_index):
        """Generate chapter content using model context window"""
        # Build chapter prompt
        chapter_info = outline['chapters'][str(chapter_index)]
        
        # Calculate target word count for this chapter
        total_outline_length = sum(len(ch['content']) for ch in outline['chapters'].values())
        chapter_target_length = int(self.len_general * (len(chapter_info['content']) / total_outline_length)) if total_outline_length > 0 else 1000
        
        chapter_prompt = f"""
        Content for the first {chapter_index} chapters has been generated. Please continue with Chapter {chapter_index+1}.
        
        Story Outline:
        {json.dumps(outline, ensure_ascii=False, indent=2)}
        
        Current Chapter: Chapter {chapter_index+1} - {chapter_info['title']}
        Chapter Summary: {chapter_info['content']}
        
        {"This is the first chapter. Focus on introducing the story background, setting, main characters, and starting the story." 
         if chapter_index == 0 else 
         "This is the final chapter. Ensure it contains a clear resolution showing conflict resolution, characters' final states, and the story world's future." 
         if chapter_index == len(outline['chapters'])-1 else ""}
        
        Requirements:
        1. Generate approximately {chapter_target_length} words
        2. Use vivid language and maintain coherent plot
        3. Strictly follow the story outline
        4. Expand content based on provided information
        5. Generate ONLY chapter content, no titles or explanations
        6. Start directly with the chapter body
        """
        
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": chapter_prompt})
        
        # Call API
        chapter_content = self._call_api(self.conversation_history)
        
        # Log API call
        self._log_api_call(f"chapter_{chapter_index+1}(context_mode)", chapter_prompt, chapter_content)
        
        return {
            "title": chapter_info['title'],
            "content": chapter_content
        }

    def generate_chapter_standalone(self, prompt, outline, chapter_index, knowledge_base, previous_chapter_ending=""):
        """Generate chapter content using LangChain standalone"""
        # Build chapter prompt
        chapter_info = outline['chapters'][str(chapter_index)]
        
        # Calculate target word count for this chapter
        total_outline_length = sum(len(ch['content']) for ch in outline['chapters'].values())
        chapter_target_length = int(self.len_general * (len(chapter_info['content']) / total_outline_length)) if total_outline_length > 0 else 1000
        
        # Prepare previous chapter ending
        prev_ending_text = """
        Previous Chapter Ending (for reference to maintain continuity and style):
        {previous_chapter_ending}
        """
        if previous_chapter_ending:
            prev_ending_text = prev_ending_text.format(previous_chapter_ending=previous_chapter_ending)
        else:
            prev_ending_text = ""
        
        # Prepare knowledge base info
        knowledge_text = """
        Context Knowledge (story setting and important information from previous chapters for continuity):
        {knowledge_info}
        """
        if self.use_knowledge_base:
            knowledge_info = knowledge_base.get_relevant_knowledge(chapter_info['content'])
            if knowledge_info:
                knowledge_text = knowledge_text.format(knowledge_info=knowledge_info)
            else:
                knowledge_text = ""
        else:
            knowledge_text = ""
        
        # Prepare chapter-specific prompts
        total_chapters = len(outline['chapters'])
        is_first_chapter = "This is the first chapter. Focus on introducing the story background, setting, main characters, and starting the story." if chapter_index == 0 else ""
        is_last_chapter = "This is the final chapter. Ensure it contains a clear resolution showing conflict resolution, characters' final states, and the story world's future." if chapter_index == total_chapters - 1 else ""
        
        # Use LangChain Expression Language (LCEL)
        chain = self.chapter_template | self.llm
        
        # Calculate chapter number
        chapter_number = chapter_index + 1
        
        # Run chain
        chapter_content = chain.invoke({
            "prompt": prompt,
            "outline": json.dumps(outline, ensure_ascii=False, indent=2),
            "chapter_index": chapter_index,
            "chapter_number": chapter_number,
            "chapter_title": chapter_info['title'],
            "chapter_summary": chapter_info['content'],
            "chapter_target_length": chapter_target_length,
            "previous_chapter_ending": prev_ending_text,
            "knowledge_info": knowledge_text,
            "is_first_chapter": is_first_chapter,
            "is_last_chapter": is_last_chapter
        })
        
        # Log API call
        prompt_content = self.chapter_template.format(
            prompt=prompt,
            outline=json.dumps(outline, ensure_ascii=False, indent=2),
            chapter_index=chapter_index,
            chapter_number=chapter_number,
            chapter_title=chapter_info['title'],
            chapter_summary=chapter_info['content'],
            chapter_target_length=chapter_target_length,
            previous_chapter_ending=prev_ending_text,
            knowledge_info=knowledge_text,
            is_first_chapter=is_first_chapter,
            is_last_chapter=is_last_chapter
        )
        self._log_api_call(f"chapter_{chapter_index+1}", prompt_content, chapter_content)
        
        # Analyze chapter content and update knowledge base
        if self.use_knowledge_base:
            chapter_summary = self.summarize_chapter(chapter_content)
            knowledge_base.update_from_chapter(chapter_summary, chapter_index)
        
        return {
            "title": chapter_info['title'],
            "content": chapter_content
        }

    def summarize_chapter(self, content):
        """Summarize chapter content using LangChain"""
        # Use LangChain Expression Language (LCEL)
        chain = self.summary_template | self.llm
        
        # Run chain
        summary_content = chain.invoke({
            "len_chapter_summary": self.len_chapter_summary,
            "content": content
        })
        
        # Log API call
        prompt_content = self.summary_template.format(
            len_chapter_summary=self.len_chapter_summary,
            content=content
        )
        self._log_api_call("chapter_summary", prompt_content, summary_content)
        
        return summary_content

    def assemble_story(self, outline, chapters):
        """Assemble story with chapter titles"""
        story = []
        story.append(f"# {outline['title']}\n\n")
        
        # Add story background as preset
        story.append(f"## Story Background\n\n{outline['background']}\n\n")
        
        # Iterate through chapters
        for idx, (chapter_id, chapter_info) in enumerate(sorted(outline['chapters'].items(), key=lambda x: int(x[0]))):
            # Chapter numbering starts from 1
            chapter_number = int(chapter_id) + 1
            title = chapter_info['title']
            content = chapters[idx]['content']  # Access list by index
            
            # Ensure content is a string and clean up format
            if hasattr(content, 'content'):
                content = content.content
            # Remove any leading 'content=' if present
            if content.startswith("content='") and content.endswith("'"):
                content = content[9:-1]
            # Convert single newlines to double newlines for proper Markdown paragraphs
            content = content.replace('\n', '\n\n')
            content = content.strip()
            
            story.append(f"## Chapter {chapter_number}: {title}\n\n{content}\n\n")
        
        return "".join(story).rstrip('\n')

    def save_knowledge_base_as_md(self):
        """Save knowledge base as Markdown file"""
        if not self.output_dir or not self.use_knowledge_base:
            return
            
        md_content = []
        md_content.append("# Knowledge Base\n\n")

        # Add story background
        if self.knowledge_base.background:
            md_content.append("## Story Background\n\n")
            md_content.append(f"{self.knowledge_base.background}\n\n")

        # Add character information
        if self.knowledge_base.characters:
            md_content.append("## Character Information\n\n")
            for char_name, char_info in self.knowledge_base.characters.items():
                md_content.append(f"### {char_name}\n\n")
                md_content.append(f"{char_info}\n\n")

        # Add setting details
        if self.knowledge_base.settings:
            md_content.append("## Setting Details\n\n")
            for setting_name, setting_info in self.knowledge_base.settings.items():
                md_content.append(f"### {setting_name}\n\n")
                md_content.append(f"{setting_info}\n\n")

        # Add key events
        if self.knowledge_base.events:
            md_content.append("## Key Events\n\n")
            for event_id, event_info in sorted(self.knowledge_base.events.items()):
                md_content.append(f"### Event {event_id}\n\n")
                md_content.append(f"{event_info}\n\n")

        # Add foreshadowing
        if self.knowledge_base.foreshadowings:
            md_content.append("## Foreshadowing\n\n")
            for foreshadow_id, foreshadow_info in sorted(self.knowledge_base.foreshadowings.items()):
                md_content.append(f"### Foreshadow {foreshadow_id}\n\n")
                md_content.append(f"{foreshadow_info}\n\n")

        # Add chapter summaries
        if self.knowledge_base.chapter_summaries:
            md_content.append("## Chapter Summaries\n\n")
            for chapter_id, summary in sorted(self.knowledge_base.chapter_summaries.items(), key=lambda x: int(x[0])):
                md_content.append(f"### Chapter {int(chapter_id)+1}\n\n")
                md_content.append(f"{summary}\n\n")

        # Save as MD file
        with open(os.path.join(self.output_dir, "knowledge_base.md"), "w", encoding="utf-8") as f:
            f.write(''.join(md_content))
        print(f"Knowledge base saved to: {os.path.join(self.output_dir, 'knowledge_base.md')}")

    def save_chapter_file(self, chapter, chapter_index):
        """Save individual chapter file"""
        if not self.save_chapters or not self.output_dir:
            return
            
        # Ensure chapters directory exists
        chapters_dir = os.path.join(self.output_dir, "chapters")
        os.makedirs(chapters_dir, exist_ok=True)
        
        # Save chapter
        filename = os.path.join(chapters_dir, f"chapter_{chapter_index+1}.txt")
        with open(filename, "w", encoding="utf-8") as f:
            # Handle different content types
            content = chapter['content'].content if hasattr(chapter['content'], 'content') else chapter['content']
            f.write(content)
        print(f"Chapter {chapter_index+1} saved: {filename}")

    def generate_story(self, prompt):
        """Main function: generate complete story"""
        # Create output directory
        clean_prompt = re.sub(r'[<>:"/\\|?*]', '_', prompt[:50])  # Use first 50 chars for dir name
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"{clean_prompt}_{timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Reset conversation history and cache
        self.conversation_history = []
        self.cache = {}
        
        # Generate story outline
        outline = self.generate_plot_outline(prompt)
        
        # Save outline
        with open(os.path.join(self.output_dir, "plot_outline.json"), "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        print(f"Story outline saved: {os.path.join(self.output_dir, 'plot_outline.json')}")
        
        # Initialize knowledge base
        if self.use_knowledge_base and not self.use_context_window:
            self.knowledge_base = KnowledgeBase()
            self.knowledge_base.initialize_from_outline(outline)
            print("Knowledge base initialized")
        
        print(f"Story outline generated with {len(outline['chapters'])} chapters")
        
        # Generate story chapter by chapter
        all_chapters = []
        
        # Sort chapters
        sorted_chapters = sorted(outline["chapters"].items(), key=lambda x: int(x[0]))
        
        for i, (chapter_id, chapter_info) in enumerate(sorted_chapters):
            print(f"\nGenerating Chapter {i+1}: {chapter_info['title']}")
            
            # Prepare previous chapter ending for non-first chapters
            previous_chapter_ending = ""
            if i > 0 and self.use_previous_ending and not self.use_context_window:
                # Handle different content types
                chapter_content = all_chapters[i-1]['content']
                if hasattr(chapter_content, 'content'):
                    chapter_content = chapter_content.content
                paragraphs = chapter_content.split('\n\n')
                if paragraphs:
                    selected_paragraphs = paragraphs[-min(self.ending_paragraphs, len(paragraphs)):]
                    previous_chapter_ending = '\n\n'.join(selected_paragraphs)
                    print(f"Loaded {len(selected_paragraphs)} paragraphs from previous chapter ending as context")
            
            # Generate chapter content
            if self.use_context_window:
                chapter = self.generate_chapter_with_context(
                    prompt,
                    outline,
                    i
                )
            else:
                chapter = self.generate_chapter_standalone(
                    prompt,
                    outline,
                    i,
                    self.knowledge_base,
                    previous_chapter_ending
                )
            
            all_chapters.append(chapter)
            
            # Immediately save chapter file
            self.save_chapter_file(chapter, i)
        
        # Assemble complete story
        story_content = self.assemble_story(outline, all_chapters)
        
        # Save complete story
        with open(os.path.join(self.output_dir, "final_story.md"), "w", encoding="utf-8") as f:
            f.write(story_content)
        print(f"Complete story saved: {os.path.join(self.output_dir, 'final_story.md')}")

        # Save knowledge base
        if self.use_knowledge_base:
            self.save_knowledge_base_as_md()

        print(f"\nStory generation complete! Output directory: {self.output_dir}")
        return self.output_dir

    def configure_settings(self):
        """Configure generator settings"""
        print("\n===== Story Generator Configuration =====")
        
        # Length configuration
        print("\n===== Story Length Settings =====")
        len_general_input = input("Enter total word count for the story (default 5000): ").strip()
        self.len_general = int(len_general_input) if len_general_input and len_general_input.isdigit() else 5000
        
        len_chapter_outline_input = input("Enter word count per chapter outline (default 100): ").strip()
        self.len_chapter_outline = int(len_chapter_outline_input) if len_chapter_outline_input and len_chapter_outline_input.isdigit() else 100
        
        chapter_count_input = input("Enter number of chapters (default 6): ").strip()
        self.chapter_count = int(chapter_count_input) if chapter_count_input and chapter_count_input.isdigit() else 6
        
        # Select generation mode
        print("\nSelect generation mode:")
        print("1. Use model context window (multi-turn conversation, maintain context)")
        print("2. Standalone chapter generation (each chapter independent API call)")
        mode_choice = input("Choose (1/2, default 2): ").strip() or "2"
        
        self.use_context_window = (mode_choice == "1")
        
        if self.use_context_window:
            print("Using model context window mode")
            # Disable knowledge base and previous chapter ending in context mode
            self.use_knowledge_base = False
            self.use_previous_ending = False
        else:
            # Options for standalone mode
            print("\nStandalone chapter generation options:")
            
            # Use knowledge base?
            kb_choice = input("Use knowledge base? (y/n, default y): ").strip().lower() or "y"
            self.use_knowledge_base = (kb_choice == "y")
            
            # If using knowledge base, set summary length
            if self.use_knowledge_base:
                len_chapter_summary_input = input("Enter chapter summary word count (default 100): ").strip()
                self.len_chapter_summary = int(len_chapter_summary_input) if len_chapter_summary_input and len_chapter_summary_input.isdigit() else 100
                
                # Use previous chapter ending?
                prev_choice = input("Use ending paragraphs from previous chapter? (y/n, default y): ").strip().lower() or "y"
                self.use_previous_ending = (prev_choice == "y")
                
                if self.use_previous_ending:
                    paragraphs = input("Number of ending paragraphs to reference (1-5, default 1): ").strip()
                    self.ending_paragraphs = int(paragraphs) if paragraphs and paragraphs.isdigit() else 1
                    self.ending_paragraphs = max(1, min(5, self.ending_paragraphs))
            else:
                self.use_previous_ending = False
        
        # Save options
        print("\nSave options:")
        save_chapters = input("Save individual chapter files? (y/n, default y): ").strip().lower() or "y"
        self.save_chapters = (save_chapters == "y")
        
        save_logs = input("Save API call logs? (y/n, default n): ").strip().lower() or "n"
        self.save_logs = (save_logs == "y")
        
        print("\nConfiguration complete!\n")

if __name__ == "__main__":
    generator = StoryGenerator()
    print("Welcome to Story Generator!")
    
    # Configure generator settings
    generator.configure_settings()
    
    print("Enter your story prompt:")
    user_prompt = input().strip()
    while not user_prompt:
        print("Prompt cannot be empty. Please enter:")
        user_prompt = input().strip()
    
    # Generate story
    generator.generate_story(user_prompt)
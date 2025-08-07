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

# 加载环境变量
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
        """获取与查询相关的知识库内容"""
        knowledge = []
        if self.background:
            knowledge.append(f"故事背景: {self.background}")
        if self.characters:
            knowledge.append(f"角色信息: {json.dumps(self.characters, ensure_ascii=False)}")
        if self.settings:
            knowledge.append(f"场景设定: {json.dumps(self.settings, ensure_ascii=False)}")
        if self.chapter_summaries:
            knowledge.append(f"章节摘要: {json.dumps(self.chapter_summaries, ensure_ascii=False)}")
        return "\n\n".join(knowledge)

    def update_from_chapter(self, chapter_content, chapter_index):
        """从章节内容更新知识库"""
        # 检查chapter_content是否为AIMessage对象，如果是则获取其content属性
        if hasattr(chapter_content, 'content'):
            chapter_content = chapter_content.content
        self.chapter_summaries[str(chapter_index)] = chapter_content

class StoryGenerator:
    def __init__(self, model_name="deepseek-chat", temperature=0.7):
        self.initialize_model(model_name, temperature)
        self.knowledge_base = KnowledgeBase()
        self.ending_paragraphs = 1  # 默认为1段结尾
        self.use_context_window = False  # 是否使用模型上下文窗口
        self.use_knowledge_base = True  # 是否使用知识库
        self.use_previous_ending = True  # 是否使用上一章结尾
        self.save_logs = True  # 是否保存日志
        self.save_chapters = True  # 是否保存章节
        self.output_dir = None
        self.conversation_history = []  # 用于多轮对话的历史记录
        self.cache = {}  # 用于API响应缓存
        
        # 新增篇幅控制变量
        self.len_general = 5000  # 小说总字数
        self.len_chapter_outline = 100  # 每章大纲字数
        self.chapter_count = 6  # 预计章节数
        self.len_chapter_summary = 100  # 知识库摘要字数

        # 初始化LangChain提示模板
        self._init_prompt_templates()

    def initialize_model(self, model_name, temperature):
        """初始化DeepSeek模型"""
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未找到DEEPSEEK_API_KEY环境变量，请在.env文件中设置")
        
        # 初始化OpenAI客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1"
        )
        
        # 初始化LangChain的ChatOpenAI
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
        """初始化LangChain提示模板"""
        # 故事大纲生成模板
        self.outline_template = PromptTemplate(
            input_variables=["background_section_length", "outline_section_length", "chapter_count", "prompt"],
            template="""
            你是一个专业的故事创作助手。用户将提供一个故事提示词，你需要生成一个详细的故事大纲。
            请严格按照JSON格式输出，不要包含任何JSON之外的文本。确保所有引号都是双引号，没有尾随逗号。
            
            JSON必须包含以下字段：
            - title: 故事标题（字符串）
            - background: 故事背景设定（字符串，约{background_section_length}字，介绍故事的世界观、环境背景、角色背景等）
            - chapters: 一个字典，键为章节序号（从0开始的字符串），值为包含title和content的字典
            
            请生成大约{chapter_count}个章节，章节设定应遵循：故事开端（角色与场景介绍）、上升情节、核心高潮、下降情节、结局的结构。
            
            JSON格式示例：
            {{
                "title": "示例故事",
                "background": "包括世界观、环境背景、角色背景等维度的详细设定",
                "chapters": {{
                    "0": {{
                        "title": "故事开端",
                        "content": "故事的起始事件，介绍主要冲突或动机，约{outline_section_length}字"
                    }},
                    "1": {{
                        "title": "发展冲突",
                        "content": "冲突升级和角色发展，约{outline_section_length}字"
                    }}
                }}
            }}
            
            故事提示词: {prompt}
            """
        )

        # 章节生成模板
        self.chapter_template = PromptTemplate(
            input_variables=["prompt", "outline", "chapter_index", "chapter_title", "chapter_summary", "chapter_target_length", "previous_chapter_ending", "knowledge_info", "is_first_chapter", "is_last_chapter", "chapter_number"],
            template="""
            你是一个专业的小说创作助手。现在我会提供给你大纲和其他参考内容，通过多次对话让你根据大纲中的章节结构，按章节顺序逐章生成内容。
            请严格参考故事大纲和相关信息，生成当前章节序号对应的小说章节内容。
            只生成章节内容，不要添加任何标题、注释或说明文字。
            直接开始章节正文，保持内容连贯。

            故事提示词: {prompt}

            故事大纲: {outline}

            现在已经根据大纲生成了前{chapter_index}章的内容，请根据大纲继续生成第{chapter_number}章的内容。

            当前章节: 第{chapter_number}章 - {chapter_title}
            章节概要: {chapter_summary}
            
            {previous_chapter_ending}
            
            {knowledge_info}
            
            {is_first_chapter}
            
            {is_last_chapter}
            
            请生成约{chapter_target_length}字的章节内容。
            """
        )

        # 章节摘要模板
        self.summary_template = PromptTemplate(
            input_variables=["len_chapter_summary", "content"],
            template="""
            请总结以下章节内容，包含本章关键事件、新出现的伏笔、角色发展等（为后续创作时的内容连贯性和逻辑性作为参考）。

            要求:
            1. 简洁明了，约{len_chapter_summary}字
            2. 突出重点，不要遗漏关键信息
            3. 保持客观，不要添加主观评价
            4. 使用Markdown格式，包含**重要事件**、**出现的角色**、**伏笔**和**其他重要信息**四个部分
            其中：
            1. **重要事件**可概括其时间，空间，或对情节的影响等
            2. **出现的角色**可列出所有出现的角色，且可概括其身份，性格，状态（如有）
            3. **伏笔线索**可概括章节中出现或回收的伏笔（尤其记录对章节内容一致性有帮助的信息，如特定编号，名称，现象，物品等）
            4. **其他重要信息**可包含其他重要信息，对以上未包含，但对章节内容一致性有价值的信息补充（如有）

            章节内容:
            {content}
            """
        )

    def _call_api(self, messages, response_format=None, max_tokens=4096):
        """调用API并处理响应"""
        # 生成缓存键
        # 将消息转换为可哈希的格式
        cache_key = str(hash(tuple((msg['role'], msg['content']) for msg in messages)))
        
        # 检查缓存
        if cache_key in self.cache:
            print("使用缓存响应")
            return self.cache[cache_key]
        
        # 调用API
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
            
            # 更新对话历史
            self.conversation_history.append({
                "role": "assistant",
                "content": content
            })
            
            # 保存到缓存
            self.cache[cache_key] = content
            return content
        except Exception as e:
            print(f"API调用出错: {e}")
            return f"[API错误: {str(e)}]"

    def _log_api_call(self, prompt_type, prompt_content, response_content):
        """记录API调用的输入输出"""
        if not self.save_logs or not self.output_dir:
            return
            
        # 确保日志目录存在
        log_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        # 生成日志文件名
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_filename = f"{prompt_type}_{timestamp}.log"
        log_path = os.path.join(log_dir, log_filename)
        
        # 记录到控制台
        print(f"\n{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 生成{prompt_type}的提示词:")
        print(f"{'='*50}")
        print(prompt_content)
        print(f"{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 生成{prompt_type}的响应:")
        print(f"{'='*50}")
        # 检查response_content类型，处理字符串和AIMessage两种情况
        response_text = response_content.content if hasattr(response_content, 'content') else response_content
        print(response_text[:500] + ("..." if len(response_text) > 500 else ""))
        print(f"{'='*50}\n")
        
        # 记录到文件
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"============= 提示词 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(prompt_content)
            f.write(f"\n\n============= 响应 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            # 检查response_content类型，处理字符串和AIMessage两种情况
            response_text = response_content.content if hasattr(response_content, 'content') else response_content
            f.write(response_text)

    def generate_plot_outline(self, prompt):
        """生成故事大纲（使用LangChain）"""
        outline_section_length = self.len_chapter_outline
        background_section_length = self.len_chapter_outline * 2
        
        # 使用LangChain Expression Language (LCEL)
        output_parser = JsonOutputParser()
        chain = self.outline_template | self.llm | output_parser
        
        # 运行链
        outline = chain.invoke({
            "background_section_length": background_section_length,
            "outline_section_length": outline_section_length,
            "chapter_count": self.chapter_count,
            "prompt": prompt
        })
        
        # 记录API调用
        prompt_content = self.outline_template.format(
            background_section_length=background_section_length,
            outline_section_length=outline_section_length,
            chapter_count=self.chapter_count,
            prompt=prompt
        )
        self._log_api_call("故事大纲", prompt_content, json.dumps(outline, ensure_ascii=False))
        
        # 验证大纲
        if not self.validate_outline(outline):
            print("大纲验证失败，使用默认大纲")
            return self.create_fallback_outline()
        
        return outline

    def validate_outline(self, outline):
        """验证大纲结构是否正确"""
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
        """创建默认大纲结构"""
        return {
            "title": "未命名故事",
            "background": "世界观设定和环境描述",
            "chapters": {
                "0": {"title": "故事开端", "content": "主角出场和初始事件"},
                "1": {"title": "发展冲突", "content": "冲突升级和角色发展"},
                "2": {"title": "高潮转折", "content": "故事高潮和关键转折点"},
                "3": {"title": "结局", "content": "问题解决和故事收尾"}
            }
        }

    def generate_chapter_with_context(self, prompt, outline, chapter_index):
        """使用模型上下文窗口生成章节内容"""
        # 构建章节提示词
        chapter_info = outline['chapters'][str(chapter_index)]
        
        # 计算该章节的目标字数
        total_outline_length = sum(len(ch['content']) for ch in outline['chapters'].values())
        chapter_target_length = int(self.len_general * (len(chapter_info['content']) / total_outline_length)) if total_outline_length > 0 else 1000
        
        chapter_prompt = f"""
        现在已经根据大纲生成了前{chapter_index}章的内容，请根据大纲继续生成第{chapter_index+1}章的内容。
        
        故事大纲:
        {json.dumps(outline, ensure_ascii=False, indent=2)}
        
        当前章节: 第{chapter_index+1}章 - {chapter_info['title']}
        章节概要: {chapter_info['content']}
        
        {"这是故事的第一章，请重点介绍故事背景、环境设定、主要人物，并展开故事开端。" 
         if chapter_index == 0 else 
         "这是故事的最后一章，请确保包含明确的结局和收尾，展示主要冲突的解决、角色的最终状态以及故事世界的后续发展。" 
         if chapter_index == len(outline['chapters'])-1 else ""}
        
        要求:
        1. 生成约{chapter_target_length}字的内容
        2. 语言生动，情节连贯
        3. 严格遵循故事大纲，
        4. 根据以上提供的信息的信息来拓展的内容，请严格根据大纲的后续发展方向来设定
        5. 只生成章节内容，不要添加任何标题、注释或说明文字
        6. 直接开始章节正文，保持内容连贯
        """
        
        # 添加到对话历史
        self.conversation_history.append({"role": "user", "content": chapter_prompt})
        
        # 调用API
        chapter_content = self._call_api(self.conversation_history)
        
        # 记录API调用
        self._log_api_call(f"第{chapter_index+1}章(上下文模式)", chapter_prompt, chapter_content)
        
        return {
            "title": chapter_info['title'],
            "content": chapter_content
        }

    def generate_chapter_standalone(self, prompt, outline, chapter_index, knowledge_base, previous_chapter_ending=""):
        """使用LangChain独立生成章节内容"""
        # 构建章节提示词
        chapter_info = outline['chapters'][str(chapter_index)]
        
        # 计算该章节的目标字数
        total_outline_length = sum(len(ch['content']) for ch in outline['chapters'].values())
        chapter_target_length = int(self.len_general * (len(chapter_info['content']) / total_outline_length)) if total_outline_length > 0 else 1000
        
        # 准备上一章结尾信息
        prev_ending_text = """
        上一章结尾内容（参考内容与语言风格，确保内容连贯且有逻辑性）:
        {previous_chapter_ending}
        """
        if previous_chapter_ending:
            prev_ending_text = prev_ending_text.format(previous_chapter_ending=previous_chapter_ending)
        else:
            prev_ending_text = ""
        
        # 准备知识库信息
        knowledge_text = """
        上下文知识（故事的基础设定，以及已生成的章节内容中的重要信息，参考这些信息以确保章节内容的连贯性和逻辑性）:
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
        
        # 准备章节特定提示
        total_chapters = len(outline['chapters'])
        is_first_chapter = "这是故事的第一章，请重点介绍故事背景、环境设定、主要人物，并展开故事开端。" if chapter_index == 0 else ""
        is_last_chapter = "这是故事的最后一章，请确保包含明确的结局和收尾，展示主要冲突的解决、角色的最终状态以及故事世界的后续发展。" if chapter_index == total_chapters - 1 else ""
        
        # 使用LangChain Expression Language (LCEL)
        # 计算章节编号（从1开始）
        chapter_number = chapter_index + 1
        
        chain = self.chapter_template | self.llm
        
        # 运行链
        chapter_content = chain.invoke({
            "prompt": prompt,
            "outline": json.dumps(outline, ensure_ascii=False, indent=2),
            "chapter_index": chapter_index,
            "chapter_title": chapter_info['title'],
            "chapter_summary": chapter_info['content'],
            "chapter_target_length": chapter_target_length,
            "previous_chapter_ending": prev_ending_text,
            "knowledge_info": knowledge_text,
            "is_first_chapter": is_first_chapter,
            "is_last_chapter": is_last_chapter,
            "chapter_number": chapter_number
        })
        
        # 记录API调用
        prompt_content = self.chapter_template.format(
            prompt=prompt,
            outline=json.dumps(outline, ensure_ascii=False, indent=2),
            chapter_index=chapter_index,
            chapter_title=chapter_info['title'],
            chapter_summary=chapter_info['content'],
            chapter_target_length=chapter_target_length,
            previous_chapter_ending=prev_ending_text,
            knowledge_info=knowledge_text,
            is_first_chapter=is_first_chapter,
            is_last_chapter=is_last_chapter,
            chapter_number=chapter_number
        )
        self._log_api_call(f"第{chapter_index+1}章", prompt_content, chapter_content)
        
        # 分析章节内容并更新知识库
        if self.use_knowledge_base:
            chapter_summary = self.summarize_chapter(chapter_content)
            knowledge_base.update_from_chapter(chapter_summary, chapter_index)
        
        return {
            "title": chapter_info['title'],
            "content": chapter_content
        }

    def summarize_chapter(self, content):
        """使用LangChain总结章节内容"""
        # 使用LangChain Expression Language (LCEL)
        chain = self.summary_template | self.llm
        
        # 运行链
        summary_content = chain.invoke({
            "len_chapter_summary": self.len_chapter_summary,
            "content": content
        })
        
        # 记录API调用
        prompt_content = self.summary_template.format(
            len_chapter_summary=self.len_chapter_summary,
            content=content
        )
        self._log_api_call("章节摘要", prompt_content, summary_content)
        
        return summary_content

    def assemble_story(self, outline, chapters):
        """组装故事并添加章节标题"""
        story = []
        story.append(f"# {outline['title']}\n\n")
        
        # 添加故事背景作为预设设定
        story.append(f"## 故事背景\n\n{outline['background']}\n\n")
        
        # 遍历所有章节
        for idx, (chapter_id, chapter_info) in enumerate(sorted(outline['chapters'].items(), key=lambda x: int(x[0]))):
            # 章节编号从1开始
            chapter_number = int(chapter_id) + 1
            title = chapter_info['title']
            content = chapters[idx]['content']  # 使用索引访问列表，并获取content字段
            
            # 确保内容是字符串并清理格式
            if hasattr(content, 'content'):
                content = content.content
            # 移除可能存在的 'content=' 前缀和 ' 后缀
            if content.startswith("content='") and content.endswith("'"):
                content = content[9:-1]
            # 将单个换行符转换为双换行符以确保正确的Markdown段落
            content = content.replace('\n', '\n\n')
            content = content.strip()
            
            story.append(f"## 第{chapter_number}章 {title}\n\n{content}\n\n")
        
        return "".join(story).rstrip('\n')

    def save_knowledge_base_as_md(self):
        """将知识库内容保存为Markdown文件"""
        if not self.output_dir or not self.use_knowledge_base:
            return
            
        md_content = []
        md_content.append("# 知识库\n\n")

        # 添加故事背景
        if self.knowledge_base.background:
            md_content.append("## 故事背景\n\n")
            md_content.append(f"{self.knowledge_base.background}\n\n")

        # 添加角色信息
        if self.knowledge_base.characters:
            md_content.append("## 角色信息\n\n")
            for char_name, char_info in self.knowledge_base.characters.items():
                md_content.append(f"### {char_name}\n\n")
                md_content.append(f"{char_info}\n\n")

        # 添加场景设定
        if self.knowledge_base.settings:
            md_content.append("## 场景设定\n\n")
            for setting_name, setting_info in self.knowledge_base.settings.items():
                md_content.append(f"### {setting_name}\n\n")
                md_content.append(f"{setting_info}\n\n")

        # 添加关键事件
        if self.knowledge_base.events:
            md_content.append("## 关键事件\n\n")
            for event_id, event_info in sorted(self.knowledge_base.events.items()):
                md_content.append(f"### 事件 {event_id}\n\n")
                md_content.append(f"{event_info}\n\n")

        # 添加伏笔
        if self.knowledge_base.foreshadowings:
            md_content.append("## 伏笔\n\n")
            for foreshadow_id, foreshadow_info in sorted(self.knowledge_base.foreshadowings.items()):
                md_content.append(f"### 伏笔 {foreshadow_id}\n\n")
                md_content.append(f"{foreshadow_info}\n\n")

        # 添加章节摘要
        if self.knowledge_base.chapter_summaries:
            md_content.append("## 章节摘要\n\n")
            for chapter_id, summary in sorted(self.knowledge_base.chapter_summaries.items(), key=lambda x: int(x[0])):
                md_content.append(f"### 第{int(chapter_id)+1}章\n\n")
                md_content.append(f"{summary}\n\n")

        # 保存为md文件
        with open(os.path.join(self.output_dir, "knowledge_base.md"), "w", encoding="utf-8") as f:
            f.write(''.join(md_content))
        print(f"知识库已保存为: {os.path.join(self.output_dir, 'knowledge_base.md')}")

    def save_chapter_file(self, chapter, chapter_index):
        """保存单个章节文件"""
        if not self.save_chapters or not self.output_dir:
            return
            
        # 确保章节文件夹存在
        chapters_dir = os.path.join(self.output_dir, "chapters")
        os.makedirs(chapters_dir, exist_ok=True)
        
        # 保存章节
        filename = os.path.join(chapters_dir, f"chapter_{chapter_index+1}.txt")
        with open(filename, "w", encoding="utf-8") as f:
            # 检查chapter['content']类型，处理字符串和AIMessage两种情况
            content = chapter['content'].content if hasattr(chapter['content'], 'content') else chapter['content']
            f.write(content)
        print(f"第{chapter_index+1}章已保存: {filename}")

    def generate_story(self, prompt):
        """主函数：生成完整故事"""
        # 创建输出目录
        clean_prompt = re.sub(r'[<>:"/\\|?*]', '_', prompt[:50])  # 取前50个字符作为目录名
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"{clean_prompt}_{timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 重置对话历史和缓存
        self.conversation_history = []
        self.cache = {}
        
        # 生成故事大纲
        outline = self.generate_plot_outline(prompt)
        
        # 保存大纲
        with open(os.path.join(self.output_dir, "plot_outline.json"), "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        print(f"故事大纲已保存: {os.path.join(self.output_dir, 'plot_outline.json')}")
        
        # 初始化知识库
        if self.use_knowledge_base and not self.use_context_window:
            self.knowledge_base = KnowledgeBase()
            self.knowledge_base.initialize_from_outline(outline)
            print("知识库已初始化")
        
        print(f"故事大纲已生成，共{len(outline['chapters'])}章")
        
        # 分章节生成故事
        all_chapters = []
        
        # 排序章节
        sorted_chapters = sorted(outline["chapters"].items(), key=lambda x: int(x[0]))
        
        for i, (chapter_id, chapter_info) in enumerate(sorted_chapters):
            print(f"\n正在生成第{i+1}章: {chapter_info['title']}")
            
            # 为除第一章外的章节准备上一章的结尾段落
            previous_chapter_ending = ""
            if i > 0 and self.use_previous_ending and not self.use_context_window:
                # 检查content是否为AIMessage对象，如果是则获取其content属性
                chapter_content = all_chapters[i-1]['content']
                if hasattr(chapter_content, 'content'):
                    chapter_content = chapter_content.content
                paragraphs = chapter_content.split('\n\n')
                if paragraphs:
                    selected_paragraphs = paragraphs[-min(self.ending_paragraphs, len(paragraphs)):]
                    previous_chapter_ending = '\n\n'.join(selected_paragraphs)
                    print(f"已加载上一章结尾的{len(selected_paragraphs)}段作为上下文")
            
            # 生成章节内容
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
            
            # 立即保存章节文件
            self.save_chapter_file(chapter, i)
        
        # 组装完整故事
        story_content = self.assemble_story(outline, all_chapters)
        
        # 保存完整故事
        with open(os.path.join(self.output_dir, "final_story.md"), "w", encoding="utf-8") as f:
            f.write(story_content)
        print(f"完整故事已保存: {os.path.join(self.output_dir, 'final_story.md')}")

        # 保存知识库
        if self.use_knowledge_base:
            self.save_knowledge_base_as_md()

        print(f"\n故事生成完成！输出目录: {self.output_dir}")
        return self.output_dir

    def configure_settings(self):
        """配置生成器设置"""
        print("\n===== 故事生成配置 =====")
        
        # 篇幅配置
        print("\n===== 故事篇幅配置 =====")
        len_general_input = input("请输入预计小说总字数(默认5000): ").strip()
        self.len_general = int(len_general_input) if len_general_input and len_general_input.isdigit() else 5000
        
        len_chapter_outline_input = input("请输入每章大纲字数(默认100): ").strip()
        self.len_chapter_outline = int(len_chapter_outline_input) if len_chapter_outline_input and len_chapter_outline_input.isdigit() else 100
        
        chapter_count_input = input("请输入预计章节数(默认6): ").strip()
        self.chapter_count = int(chapter_count_input) if chapter_count_input and chapter_count_input.isdigit() else 6
        
        # 选择生成模式
        print("\n选择生成模式:")
        print("1. 使用模型上下文窗口（多轮对话，保持上下文）")
        print("2. 独立章节生成（每章独立调用API）")
        mode_choice = input("请选择(1/2, 默认2): ").strip() or "2"
        
        self.use_context_window = (mode_choice == "1")
        
        if self.use_context_window:
            print("已选择使用模型上下文窗口模式")
            # 上下文模式下不使用知识库和上一章结尾
            self.use_knowledge_base = False
            self.use_previous_ending = False
        else:
            # 独立章节生成模式下的选项
            print("\n独立章节生成模式选项:")
            
            # 是否使用知识库
            kb_choice = input("是否使用知识库? (y/n, 默认y): ").strip().lower() or "y"
            self.use_knowledge_base = (kb_choice == "y")
            
            # 如果使用知识库，询问摘要字数
            if self.use_knowledge_base:
                len_chapter_summary_input = input("请输入知识库摘要每章字数(默认100): ").strip()
                self.len_chapter_summary = int(len_chapter_summary_input) if len_chapter_summary_input and len_chapter_summary_input.isdigit() else 100
                
                # 是否使用上一章结尾
                prev_choice = input("是否在生成章节时使用上一章的结尾段落? (y/n, 默认y): ").strip().lower() or "y"
                self.use_previous_ending = (prev_choice == "y")
                
                if self.use_previous_ending:
                    paragraphs = input("请输入每章生成时参考的上一章结尾段落数 (1-5, 默认1): ").strip()
                    self.ending_paragraphs = int(paragraphs) if paragraphs and paragraphs.isdigit() else 1
                    self.ending_paragraphs = max(1, min(5, self.ending_paragraphs))
            else:
                self.use_previous_ending = False
        
        # 保存选项
        print("\n保存选项:")
        save_chapters = input("是否保存每章节的单独文件? (y/n, 默认y): ").strip().lower() or "y"
        self.save_chapters = (save_chapters == "y")
        
        save_logs = input("是否保存API调用日志? (y/n, 默认n): ").strip().lower() or "n"
        self.save_logs = (save_logs == "y")
        
        print("\n配置完成！\n")

if __name__ == "__main__":
    generator = StoryGenerator()
    print("欢迎使用故事生成器！")
    
    # 配置生成器设置
    generator.configure_settings()
    
    print("请输入您的故事提示词：")
    user_prompt = input().strip()
    while not user_prompt:
        print("提示词不能为空，请重新输入：")
        user_prompt = input().strip()
    
    # 生成故事
    generator.generate_story(user_prompt)
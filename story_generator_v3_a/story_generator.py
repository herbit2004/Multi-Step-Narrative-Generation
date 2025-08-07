import os
import json
import re
import time
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class NaturalLanguageKnowledgeBase:
    def __init__(self, initial_prompt):
        self.history = []  # 存储历史知识快照
        self.current_state = f"""
故事背景：{initial_prompt}
当前状态：
- 时间线：未开始
- 主要角色：未引入
- 核心矛盾：未展开
"""
    
    def update(self, chapter_content, chapter_index, llm):
        """使用LLM更新知识状态"""
        # 使用三引号字符串避免f-string中的反斜杠问题
        update_prompt = f"""
[当前知识状态]
{self.current_state}

[新章节内容 - 第{chapter_index+1}章]
{chapter_content}

[更新任务]
请根据新章节内容，用自然语言更新知识状态，用以为后文补充说明当前剧情在大纲的基础上的发展（更新后总字数限制在{50 + (chapter_index + 1) * len_coef * 5}字内）
可包含以下方面（如有）：
1. 时间线进展：描述事件发生的先后顺序
2. 角色发展：更新主要角色的状态、性格、身份、动机和关系变化（尽可能保留）
3. 关键设定变化：记录新揭示的世界规则/场景细节
4. 未解伏笔：列出新出现的悬念（若伏笔于大纲无关，可优先忽略）
5. 主题深化：分析故事主题如何体现

输出要求：
- 保留之前仍有效的知识
- 只修改需要更新的部分
- 尽可能压缩
- 对于大纲主题故事发展无关的线索无需记录
- 使用清晰的结构化自然语言
- 语言严谨朴素，杜绝抽象，避免歧义
- 保持与原有知识的一致性
"""
        
        # 调用LLM更新知识
        response = llm.invoke(update_prompt)
        self.current_state = response.content
        self.history.append({
            "chapter": chapter_index,
            "knowledge": self.current_state
        })
        return self.current_state
    
    def get_context(self, max_tokens=1000, llm=None):
        """智能压缩知识为上下文"""
        if len(self.current_state) <= max_tokens:
            return self.current_state
        
        # 让LLM压缩知识
        compression_prompt = f"""
[完整知识状态]
{self.current_state}

请将以上知识压缩到{max_tokens}token以内，保留对后续创作最关键的信息：
- 故事最初开端
- 已经历的关键情节
- 已出现角色及其身份、性格等特征
- 角色当前状态和动机
- 未解决的核心矛盾
- 待回收的关键伏笔
- 最近发生的重要事件

输出要求：
- 保持自然语言流畅性
- 不要遗漏关键情节要素
- 保留角色关系变化
"""
        response = llm.invoke(compression_prompt)
        return response.content
    
    def save_to_md(self, output_dir):
        """将知识库保存为Markdown文件"""
        md_content = ["# 自然语言知识库\n\n"]
        
        # 添加当前知识状态
        md_content.append("## 当前知识状态\n\n")
        md_content.append(f"{self.current_state}\n\n")
        
        # 添加历史版本
        if self.history:
            md_content.append("## 历史版本\n\n")
            for entry in self.history:
                md_content.append(f"### 第{entry['chapter']+1}章后\n\n")
                md_content.append(f"{entry['knowledge']}\n\n")
        
        # 保存文件
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "natural_knowledge_base.md"), "w", encoding="utf-8") as f:
            f.write("".join(md_content))

class StoryGenerator:
    def __init__(self, model_name="deepseek-chat", temperature=0.7):
        self.initialize_model(model_name, temperature)
        self.knowledge_base = None
        self.ending_paragraphs = 1
        self.knowledge_compression_threshold = 1200  # 知识库压缩阈值

    def initialize_model(self, model_name, temperature):
        """初始化DeepSeek模型"""
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未找到DEEPSEEK_API_KEY环境变量，请在.env文件中设置")
        
        self.llm = ChatOpenAI(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=temperature,
            cache=False
        )
        return self.llm

    def _log_api_call(self, prompt_type, prompt_content, response_content, output_dir):
        """记录API调用的输入输出"""
        log_dir = os.path.join(output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_filename = f"{prompt_type}_{timestamp}.log"
        log_path = os.path.join(log_dir, log_filename)
        
        print(f"\n{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 生成{prompt_type}的提示词:")
        print(f"{'='*50}")
        print(prompt_content)
        print(f"{'='*50}")
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 生成{prompt_type}的响应:")
        print(f"{'='*50}")
        print(response_content[:500] + ("..." if len(response_content) > 500 else ""))
        print(f"{'='*50}\n")
        
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"============= 提示词 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(prompt_content)
            f.write(f"\n\n============= 响应 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(response_content)

    def generate_plot_outline(self, prompt, len_coef=20, output_dir=None):
        """生成故事大纲"""
        outline_section_length = len_coef * 5
        background_section_length = outline_section_length * 2
        
        outline_prompt = PromptTemplate(
            input_variables=["prompt", "outline_section_length", "background_section_length"],
            template="""基于以下提示，生成一个详细的故事大纲：
{prompt}
请以严格的JSON格式输出，确保格式正确。JSON必须包含以下字段：
- title: 故事标题（字符串）
- background: 故事背景设定（字符串）
- chapters: 一个字典，键为章节序号（从0开始的字符串），值为包含title和content的字典

JSON格式示例：
{{
    "title": "示例故事",
    "background": "包括世界观、环境背景、角色背景等维度的详细设定，约{background_section_length}字",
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

重要要求：
1. 输出必须是严格有效的JSON格式
2. 不要包含任何JSON之外的文本
3. 确保所有引号都是双引号
4. 确保没有尾随逗号
5. 章节序号必须是字符串类型（如"0"、"1"）
6. background字段内容字数应为约{background_section_length}字
7. 章节content字数应为约{outline_section_length}字"""
        )
        
        formatted_prompt = outline_prompt.format(
            prompt=prompt,
            outline_section_length=outline_section_length,
            background_section_length=background_section_length
        )
        
        chain = outline_prompt | self.llm
        result = chain.invoke({
            "prompt": prompt,
            "outline_section_length": outline_section_length,
            "background_section_length": background_section_length
        })
        outline_str = self._extract_content(result)
        
        if output_dir:
            self._log_api_call("故事大纲", formatted_prompt, outline_str, output_dir)
        
        return self.parse_and_repair_json(outline_str)

    def parse_and_repair_json(self, json_str):
        """解析并修复可能的JSON格式错误"""
        try:
            outline = json.loads(json_str)
            if self.validate_outline(outline):
                return outline
        except json.JSONDecodeError:
            pass
        
        json_match = re.search(r'\{[\s\S]*\}', json_str)
        if json_match:
            try:
                repaired = json_match.group()
                repaired = repaired.replace("'", '"')
                repaired = re.sub(r',\s*\}', '}', repaired)
                repaired = re.sub(r',\s*\]', ']', repaired)
                repaired = re.sub(r'(\w+)\s*:', r'"\1":', repaired)
                
                outline = json.loads(repaired)
                if self.validate_outline(outline):
                    return outline
            except json.JSONDecodeError:
                pass
        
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

    def validate_outline(self, outline):
        """验证大纲结构是否正确"""
        if not isinstance(outline, dict):
            return False
        if 'title' not in outline or not isinstance(outline['title'], str):
            return False
        if 'background' not in outline or not isinstance(outline['background'], str):
            if 'chapters' in outline and isinstance(outline['chapters'], dict):
                for chapter_id, chapter_info in outline['chapters'].items():
                    if isinstance(chapter_info, dict) and chapter_info.get('title') == '故事背景':
                        outline['background'] = chapter_info['content']
                        del outline['chapters'][chapter_id]
                        new_chapters = {}
                        for i, (_, chapter) in enumerate(sorted(outline['chapters'].items(), key=lambda x: int(x[0]))):
                            new_chapters[str(i)] = chapter
                        outline['chapters'] = new_chapters
                        break
            else:
                return False
        if 'chapters' not in outline or not isinstance(outline['chapters'], dict):
            return False
        return True

    def generate_chapter(self, prompt, outline, chapter_index, previous_chapter_ending="", output_dir=None):
        """生成单个章节"""
        # 初始化知识库（如果尚未初始化）
        if not hasattr(self, 'knowledge_base') or not self.knowledge_base:
            self.knowledge_base = NaturalLanguageKnowledgeBase(outline['background'])
        
        # 获取知识上下文
        context = self.knowledge_base.get_context(
            max_tokens=self.knowledge_compression_threshold,
            llm=self.llm
        )
        
        # 构建章节提示词
        outline_structure = '\n'.join([f'第{int(k)+1}章 {v["title"]}: {v["content"]}' for k, v in outline['chapters'].items()])
        
        chapter_prompt = f"""
[创作身份]
你是一位专业小说家，正在创作一个连贯的长篇故事

[知识上下文]
{context}

[完整故事大纲]
标题：{outline['title']}
{outline_structure}

[当前章节]
第{chapter_index+1}章 - {outline['chapters'][str(chapter_index)]['title']}
章节功能：{outline['chapters'][str(chapter_index)]['content']}
"""

        # 添加首尾章特殊提示
        if chapter_index == 0:
            chapter_prompt += "\n[首章要求]\n这是故事的第一章，请重点介绍故事背景、环境设定、主要人物，并展开故事开端。"
        elif chapter_index == len(outline['chapters'])-1:
            chapter_prompt += "\n[终章要求]\n这是故事的最后一章，请确保包含明确的结局和收尾，展示主要冲突的解决、角色的最终状态以及故事世界的后续发展。"

        chapter_prompt += f"""

[衔接要求]
{("上一章结尾：" + previous_chapter_ending) if previous_chapter_ending else "这是故事的第一章"}

[创作任务]
请生成本章节的完整内容，要求：
1. 严格遵循故事大纲和现有知识
2. 以故事大纲为主导发展剧情
3. 以知识上下文为辅助确保与上文内容的一致性
4. 根据上一章结尾，自然衔接前文情节
5. 保持语言风格一致
6. 字数约{len(outline['chapters'][str(chapter_index)]['content']) * 10}字

[输出格式]
直接输出章节内容，一定不要包含章节标题或额外说明"""
        
        # 调用LLM生成章节
        try:
            response = self.llm.invoke(chapter_prompt)
            chapter_content = response.content
        except Exception as e:
            print(f"生成章节时出错: {e}")
            chapter_content = f"[章节生成失败: {str(e)}]"
        
        # 记录API调用
        if output_dir:
            self._log_api_call(f"第{chapter_index+1}章", chapter_prompt, chapter_content, output_dir)
        
        # 更新知识库
        self.knowledge_base.update(chapter_content, chapter_index, self.llm)
        
        return {
            "title": outline['chapters'][str(chapter_index)]['title'],
            "content": chapter_content
        }

    def _extract_content(self, result):
        """从模型结果中提取纯文本内容"""
        if hasattr(result, 'content'):
            return result.content
        elif isinstance(result, dict):
            return result.get('text', '') or result.get('content', '') or str(result)
        else:
            return str(result)

    def assemble_story(self, outline, chapters):
        """组装故事并添加章节标题"""
        story = []
        story.append(f"# {outline['title']}\n\n")
        story.append(f"## 故事背景\n\n{outline['background']}\n\n")
        
        for idx, (chapter_id, chapter_info) in enumerate(sorted(outline['chapters'].items(), key=lambda x: int(x[0]))):
            chapter_number = int(chapter_id) + 1
            title = chapter_info['title']
            content = chapters[idx]['content']
            story.append(f"## 第{chapter_number}章 {title}\n\n{content}\n\n")
        
        return "".join(story).rstrip('\n')

    def generate_story(self, prompt, len_coef, ending_paragraphs=1):
        """生成完整故事"""
        self.ending_paragraphs = ending_paragraphs
        
        clean_prompt = re.sub(r'[<>:"/\\|?*]', '_', prompt)
        output_dir = clean_prompt
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成故事大纲
        outline = self.generate_plot_outline(prompt, len_coef, output_dir)
        
        # 初始化自然语言知识库
        self.knowledge_base = NaturalLanguageKnowledgeBase(outline['background'])
        
        # 保存大纲
        with open(os.path.join(output_dir, "plot_outline.json"), "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        
        print(f"故事大纲已生成，共{len(outline['chapters'])}章")
        
        # 分章节生成故事
        all_chapters = []
        for i, (chapter_id, chapter_info) in enumerate(outline["chapters"].items()):
            print(f"正在生成第{i+1}章: {chapter_info['title']}")
            
            previous_chapter_ending = ""
            if i > 0:
                paragraphs = all_chapters[i-1]['content'].split('\n\n')
                if len(paragraphs) > 0:
                    selected_paragraphs = paragraphs[-min(self.ending_paragraphs, len(paragraphs)):]
                    previous_chapter_ending = '\n\n'.join(selected_paragraphs)
                    print(f"已加载上一章结尾的{len(selected_paragraphs)}段作为上下文")
                
            chapter_content = self.generate_chapter(
                prompt,
                outline,
                i,
                previous_chapter_ending,
                output_dir
            )
            all_chapters.append(chapter_content)
            
            chapters_dir = os.path.join(output_dir, "chapters")
            os.makedirs(chapters_dir, exist_ok=True)
            
            with open(os.path.join(chapters_dir, f"chapter_{i+1}.txt"), "w", encoding="utf-8") as f:
                f.write(chapter_content['content'])
        
        # 组装完整故事
        story_content = self.assemble_story(outline, all_chapters)
        
        # 保存完整故事
        with open(os.path.join(output_dir, "final_story.md"), "w", encoding="utf-8") as f:
            f.write(story_content)

        # 保存知识库
        self.knowledge_base.save_to_md(output_dir)

        print(f"故事生成完成！输出目录: {output_dir}")
        return output_dir

if __name__ == "__main__":
    generator = StoryGenerator()
    print("欢迎使用故事生成器！")
    print("请输入您的故事提示词：")
    user_prompt = input().strip()
    while not user_prompt:
        print("提示词不能为空，请重新输入：")
        user_prompt = input().strip()
    
    print("请输入篇幅系数(默认为20，数值越大故事越长)：")
    len_coef_input = input().strip()
    len_coef = int(len_coef_input) if len_coef_input and len_coef_input.isdigit() else 20
    
    ending_paragraphs_input = input("请输入每章生成时参考的上一章结尾段落数 (1-5, 默认1): \n")
    ending_paragraphs = int(ending_paragraphs_input) if ending_paragraphs_input and ending_paragraphs_input.isdigit() else 1
    ending_paragraphs = max(1, min(5, ending_paragraphs))
    
    generator.generate_story(user_prompt, len_coef, ending_paragraphs)
def _update_knowledge_base(self, new_content, chapter_index):
    log_dir = os.path.join(self.workspace, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # 记录知识库更新提示词
    update_prompt = self._build_update_prompt(new_content, chapter_index)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'知识库更新_第{chapter_index}章_{timestamp}.log')
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f'============= 知识库更新提示词 ({datetime.now().strftime("%Y-%m-%d %H:%M:%S")}) =============\n')
        f.write(update_prompt + '\n\n')
        
        # 记录API调用和响应
        f.write(f'============= API请求 ({datetime.now().strftime("%Y-%m-%d %H:%M:%S")}) =============\n')
        response = self._call_llm_api(update_prompt)
        f.write(response + '\n\n')
    
    self.knowledge_base.update(response)
    return response
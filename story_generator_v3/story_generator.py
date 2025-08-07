import os
import json
import re
import time
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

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
        # 简单实现：返回所有知识库内容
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
        # 这里应该有更复杂的逻辑来提取知识
        self.chapter_summaries[str(chapter_index)] = chapter_content

class StoryGenerator:
    def __init__(self, model_name="deepseek-chat", temperature=0.7):
        self.initialize_model(model_name, temperature)
        self.knowledge_base = KnowledgeBase()
        self.ending_paragraphs = 1  # 默认为1段结尾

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
            cache=False  # 禁用缓存
        )
        return self.llm

    def _log_api_call(self, prompt_type, prompt_content, response_content, output_dir):
        """记录API调用的输入输出"""
        # 确保日志目录存在
        log_dir = os.path.join(output_dir, "logs")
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
        print(response_content[:500] + ("..." if len(response_content) > 500 else ""))
        print(f"{'='*50}\n")
        
        # 记录到文件
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"============= 提示词 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(prompt_content)
            f.write(f"\n\n============= 响应 ({time.strftime('%Y-%m-%d %H:%M:%S')}) =============\n")
            f.write(response_content)

    def generate_plot_outline(self, prompt, len_coef=20, output_dir=None):
        """生成故事大纲"""
        outline_section_length = len_coef * 5
        background_section_length = outline_section_length * 2  # 故事背景长度为普通章节概要的两倍
        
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
7. 章节content字数应为约{outline_section_length}字
8. 章节设定遵循：故事开端（角色与场景介绍）、上升情节、核心高潮、下降情节、结局，的结构，可再细化或根据具体情节调整
9. 如果无法生成有效JSON，请返回空对象{{}}"""
        )
        
        # 生成完整提示词
        formatted_prompt = outline_prompt.format(prompt=prompt, outline_section_length=outline_section_length, background_section_length=background_section_length)
        
        chain = outline_prompt | self.llm
        result = chain.invoke({"prompt": prompt, "outline_section_length": outline_section_length, "background_section_length": background_section_length})
        outline_str = self._extract_content(result)
        
        # 记录API调用
        if output_dir:
            self._log_api_call("故事大纲", formatted_prompt, outline_str, output_dir)

        
        return self.parse_and_repair_json(outline_str)

    def parse_and_repair_json(self, json_str):
        """解析并修复可能的JSON格式错误"""
        # 尝试直接解析
        try:
            outline = json.loads(json_str)
            if self.validate_outline(outline):
                return outline
        except json.JSONDecodeError:
            pass
        
        # 尝试提取JSON部分
        json_match = re.search(r'\{{[\s\S]*\}}', json_str)
        if json_match:
            try:
                # 常见错误修复
                repaired = json_match.group()
                repaired = repaired.replace("'", '"')  # 单引号转双引号
                repaired = re.sub(r',\s*\}}', '}}', repaired)  # 修复尾随逗号
                repaired = re.sub(r',\s*\]', ']', repaired)  # 修复尾随逗号
                repaired = re.sub(r'(\w+)\s*:', r'"\1":', repaired)  # 键加引号
                
                outline = json.loads(repaired)
                if self.validate_outline(outline):
                    return outline
            except json.JSONDecodeError:
                pass
        
        # 最终回退方案
        return self.create_fallback_outline()

    def validate_outline(self, outline):
        """验证大纲结构是否正确"""
        if not isinstance(outline, dict):
            return False
        if 'title' not in outline or not isinstance(outline['title'], str):
            return False
        if 'background' not in outline or not isinstance(outline['background'], str):
            # 如果没有background字段，尝试从chapters中提取
            if 'chapters' in outline and isinstance(outline['chapters'], dict):
                for chapter_id, chapter_info in outline['chapters'].items():
                    if isinstance(chapter_info, dict) and chapter_info.get('title') == '故事背景':
                        # 提取故事背景并重构大纲
                        outline['background'] = chapter_info['content']
                        del outline['chapters'][chapter_id]
                        # 重新编号章节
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

    def generate_chapter(self, prompt, outline, chapter_index, knowledge_base, len_coef, previous_chapter_ending="", output_dir=None):
        # 构建章节提示词
        chapter_prompt = f"{prompt}\n\n"
        
        # 如果有上一章结尾，添加到提示词中
        if previous_chapter_ending:
            chapter_prompt += f"以下是上一章的结尾部分，请注意保持故事的连贯性：\n{previous_chapter_ending}\n\n"
        
        chapter_prompt += f"故事大纲:\n{json.dumps(outline, ensure_ascii=False)}\n\n"
        chapter_prompt += f"当前章节: {chapter_index+1}. {outline['chapters'][str(chapter_index)]['title']}\n"
        chapter_prompt += f"章节概要: {outline['chapters'][str(chapter_index)]['content']}\n\n"
        
        # 添加知识库信息
        knowledge_info = knowledge_base.get_relevant_knowledge(outline['chapters'][str(chapter_index)]['content'])
        if knowledge_info:
            chapter_prompt += f"相关背景知识:\n{knowledge_info}\n\n"
        
        # 添加章节特定提示
        total_chapters = len(outline['chapters'])
        if chapter_index == 0:
            # 第一章提示
            chapter_prompt += "这是故事的第一章，请重点介绍故事背景、环境设定、主要人物，并展开故事开端。\n\n"
        elif chapter_index == total_chapters - 1:
            # 最后一章提示
            chapter_prompt += "这是故事的最后一章，请确保包含明确的结局和收尾，展示主要冲突的解决、角色的最终状态以及故事世界的后续发展。\n\n"
        
        # 添加长度控制
        chapter_prompt += f"请生成这一章节的详细内容，长度约为{len(outline['chapters'][str(chapter_index)]['content']) * 10}字左右，语言生动，情节连贯。"
        chapter_prompt += "请确保本章内容严格遵循故事大纲，并与前面章节摘要(如有)中的信息保持一致，在严谨的逻辑关系下专注本章内容的生成。\n\n"
        chapter_prompt += "\n\n严格要求：\n1. 只生成章节内容，不要添加任何标题、注释或说明文字\n2. 不要包含'接下来故事可能会沿着这些方向发展'等预测性内容\n3. 不要包含'希望这个故事开头能满足您的要求'等客套话\n4. 直接开始章节正文，保持内容连贯"
        
        # 调用LLM生成章节内容
        try:
            response = self.llm.invoke(chapter_prompt)
            chapter_content = response.content
        except Exception as e:
            print(f"生成章节时出错: {e}")
            chapter_content = f"[章节内容生成失败: {str(e)}]"
        
        # 记录API调用
        if output_dir:
            self._log_api_call(f"第{chapter_index+1}章", chapter_prompt, chapter_content, output_dir)

        
        # 分析章节内容并更新知识库
        # 先总结章节内容
        chapter_summary = self.summarize_chapter(chapter_content, len_coef, output_dir)
        knowledge_base.update_from_chapter(chapter_summary, chapter_index)
        
        # 返回章节信息
        return {
            "title": outline['chapters'][str(chapter_index)]['title'],
            "content": chapter_content
        }
    def summarize_chapter(self, content, len_coef=20, output_dir=None):
        """总结章节内容"""
        # 计算摘要长度要求
        summary_length = len_coef * 5
        
        summary_prompt = PromptTemplate(
            input_variables=["content", "summary_length"],
            template="""请总结以下章节内容，包含本章关键事件、新出现的伏笔、角色发展等：

{content}

要求：
1. 简洁明了，约{summary_length}字
2. 突出重点，不要遗漏关键信息，尤其是新增设定
3. 保持客观，不要添加主观评价
4. 使用Markdown格式，包含**关键事件**、**伏笔**和**角色发展**三个部分"""
        )
        
        # 生成完整提示词
        formatted_prompt = summary_prompt.format(content=content, summary_length=summary_length)
        
        chain = summary_prompt | self.llm
        result = chain.invoke({"content": content, "summary_length": summary_length})
        summary_content = self._extract_content(result)
        
        # 记录API调用
        if output_dir:
            self._log_api_call("章节摘要", formatted_prompt, summary_content, output_dir)

        
        return summary_content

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
        
        # 添加故事背景作为预设设定
        story.append(f"## 故事背景\n\n{outline['background']}\n\n")
        
        # 遍历所有章节
        for idx, (chapter_id, chapter_info) in enumerate(sorted(outline['chapters'].items(), key=lambda x: int(x[0]))):
            # 章节编号从1开始
            chapter_number = int(chapter_id) + 1
            title = chapter_info['title']
            content = chapters[idx]['content']  # 使用索引访问列表，并获取content字段
            story.append(f"## 第{chapter_number}章 {title}\n\n{content}\n\n")
        
        return "".join(story).rstrip('\n')

    def save_knowledge_base_as_md(self, output_dir):
        """将知识库内容保存为Markdown文件"""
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
        with open(os.path.join(output_dir, "knowledge_base.md"), "w", encoding="utf-8") as f:
            f.write(''.join(md_content))
        print(f"知识库已保存为: {os.path.join(output_dir, 'knowledge_base.md')}")

    def generate_story(self, prompt, len_coef, ending_paragraphs=1):
        self.ending_paragraphs = ending_paragraphs
        
        # 创建输出目录
        # 使用完整提示词作为目录名，不在output文件夹下
        # 清理提示词中的非法字符
        clean_prompt = re.sub(r'[<>:"/\\|?*]', '_', prompt)
        output_dir = clean_prompt  # 只使用提示词，不添加时间戳
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成故事大纲
        outline = self.generate_plot_outline(prompt, len_coef, output_dir)

        # 初始化结构化知识库
        self.knowledge_base = KnowledgeBase()
        self.knowledge_base.initialize_from_outline(outline)
        
        # 保存大纲
        with open(os.path.join(output_dir, "plot_outline.json"), "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        
        print(f"故事大纲已生成，共{len(outline['chapters'])}章")
        
        # 分章节生成故事
        all_chapters = []
        for i, (chapter_id, chapter_info) in enumerate(outline["chapters"].items()):
            print(f"正在生成第{i+1}章: {chapter_info['title']}")
            
            # 为除第一章外的章节准备上一章的结尾段落
            previous_chapter_ending = ""
            if i > 0:
                # 从上一章内容中提取最后ending_paragraphs段
                paragraphs = all_chapters[i-1]['content'].split('\n\n')
                # 确保至少有一个段落
                if len(paragraphs) > 0:
                    # 取最后ending_paragraphs段
                    selected_paragraphs = paragraphs[-min(self.ending_paragraphs, len(paragraphs)):]
                    previous_chapter_ending = '\n\n'.join(selected_paragraphs)
                    print(f"已加载上一章结尾的{len(selected_paragraphs)}段作为上下文")
                
            # 生成章节内容
            chapter_content = self.generate_chapter(
                prompt,
                outline,
                i,
                self.knowledge_base,
                len_coef,
                previous_chapter_ending,
                output_dir
            )
            all_chapters.append(chapter_content)
            
            # 确保章节文件夹存在
            chapters_dir = os.path.join(output_dir, "chapters")
            os.makedirs(chapters_dir, exist_ok=True)
            
            # 保存章节内容到chapters文件夹
            with open(os.path.join(chapters_dir, f"chapter_{i+1}.txt"), "w", encoding="utf-8") as f:
                f.write(chapter_content['content'])
        
        # 组装完整故事
        story_content = self.assemble_story(outline, all_chapters)
        
        # 保存完整故事
        with open(os.path.join(output_dir, "final_story.md"), "w", encoding="utf-8") as f:
            f.write(story_content)

        # 保存知识库为md文件
        self.save_knowledge_base_as_md(output_dir)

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
    
    # 添加结尾段落数量的交互设置
    ending_paragraphs_input = input("请输入每章生成时参考的上一章结尾段落数 (1-5, 默认1): \n")
    ending_paragraphs = int(ending_paragraphs_input) if ending_paragraphs_input and ending_paragraphs_input.isdigit() else 1
    ending_paragraphs = max(1, min(5, ending_paragraphs))  # 限制在1-5之间
    
    generator.generate_story(user_prompt, len_coef, ending_paragraphs)
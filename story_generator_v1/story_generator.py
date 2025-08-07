import os
import json
import re
import time
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class StoryGenerator:
    def __init__(self):
        self.llm = self.initialize_model()

    def initialize_model(self):
        """初始化DeepSeek模型"""
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("未找到DEEPSEEK_API_KEY环境变量，请在.env文件中设置")
        
        return ChatOpenAI(
            model="deepseek-chat",
            openai_api_key=api_key,
            openai_api_base="https://api.deepseek.com/v1",
            temperature=0.7,
            cache=False  # 禁用缓存
        )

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
        
        outline_prompt = PromptTemplate(
            input_variables=["prompt", "outline_section_length"],
            template="""基于以下提示，生成一个详细的故事大纲：

{prompt}

请以严格的JSON格式输出，确保格式正确。JSON必须包含以下字段：
- title: 故事标题（字符串）
- chapters: 一个字典，键为章节序号（从0开始的字符串），值为包含title和content的字典

JSON格式示例：
{{
    "title": "示例故事",
    "chapters": {{
        "0": {{
            "title": "故事背景",
            "content": "包括世界观、环境背景、角色背景等维度的详细设定，约{outline_section_length}字"
        }},
        "1": {{
            "title": "故事开端",
            "content": "故事的起始事件，介绍主要冲突或动机，约{outline_section_length}字"
        }}
    }}
}}

重要要求：
1. 输出必须是严格有效的JSON格式
2. 不要包含任何JSON之外的文本
3. 确保所有引号都是双引号
4. 确保没有尾随逗号
5. 章节序号必须是字符串类型（如"0"、"1"）
6. 如果无法生成有效JSON，请返回空对象{{}}"""
        )
        
        # 生成完整提示词并记录日志
        formatted_prompt = outline_prompt.format(prompt=prompt, outline_section_length=outline_section_length)
        
        chain = outline_prompt | self.llm
        result = chain.invoke({"prompt": prompt, "outline_section_length": outline_section_length})
        outline_str = result.content if hasattr(result, 'content') else str(result)
        
        # 记录API调用
        if output_dir:
            self._log_api_call("故事大纲", formatted_prompt, outline_str, output_dir)
        
        # 解析大纲
        outline = self.parse_and_repair_json(outline_str)
        
        return outline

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
        if 'chapters' not in outline or not isinstance(outline['chapters'], dict):
            return False
        return True

    def create_fallback_outline(self):
        """创建默认大纲结构"""
        return {
            "title": "未命名故事",
            "chapters": {
                "0": {"title": "故事背景", "content": "世界观设定和环境描述"},
                "1": {"title": "故事开端", "content": "主角出场和初始事件"},
                "2": {"title": "发展冲突", "content": "冲突升级和角色发展"},
                "3": {"title": "高潮转折", "content": "故事高潮和关键转折点"},
                "4": {"title": "结局", "content": "问题解决和故事收尾"}
            }
        }

    def generate_chapter(self, title, content, outline, len_coef=20, output_dir=None):
        """根据标题、内容和完整大纲生成章节文本"""
        # 计算章节长度要求
        chapter_length = len_coef * 80
        
        chapter_prompt = PromptTemplate(
            input_variables=["title", "content", "outline", "chapter_length"],
            template="""请根据以下标题、概要和完整故事大纲，撰写详细的故事章节：

标题: {title}
概要: {content}

完整故事大纲: 
{outline}

要求：
1. 语言生动，细节丰富
2. 保持连贯性和逻辑性，与整体故事大纲保持一致
3. 符合整体故事风格
4. 章节长度约{chapter_length}字
5. 不要在章节前添加额外标题
6. 请严格专注于当前章节《{title}》的内容创作，不要涉及其他章节的情节
7. 故事大纲仅作为整体框架参考，无需一次性生成所有章节内容"""
        )
        
        # 生成完整提示词并记录日志
        formatted_prompt = chapter_prompt.format(title=title, content=content, outline=json.dumps(outline, ensure_ascii=False), chapter_length=chapter_length)
        
        chain = chapter_prompt | self.llm
        result = chain.invoke({"title": title, "content": content, "outline": json.dumps(outline, ensure_ascii=False), "chapter_length": chapter_length})
        chapter_content = result.content if hasattr(result, 'content') else str(result)
        
        # 记录API调用
        if output_dir:
            self._log_api_call(f"章节_{title}", formatted_prompt, chapter_content, output_dir)
        
        return chapter_content

    def assemble_story(self, outline, chapters):
        """组装故事并添加章节标题"""
        story = []
        story.append(f"# {outline['title']}\n\n")
        
        # 遍历所有章节
        for chapter_id, chapter_info in sorted(outline['chapters'].items(), key=lambda x: int(x[0])):
            title = chapter_info['title']
            content = chapters[chapter_id]
            story.append(f"## {title}\n\n{content}\n\n")
        
        return "".join(story).rstrip('\n')

    def generate_story(self, prompt, len_coef=20):
        """生成完整故事的主函数"""
        # 步骤1: 生成故事大纲
        print("正在生成故事大纲...")
        
        # 创建输出目录
        output_dir = re.sub(r'[<>:,?"*|/\\ ]', '_', prompt.strip())[:50]
        os.makedirs(output_dir, exist_ok=True)
        print(f"输出目录: {output_dir}")
        
        # 生成故事大纲
        outline = self.generate_plot_outline(prompt, len_coef, output_dir)
        
        # 保存大纲
        with open(os.path.join(output_dir, "plot_outline.json"), "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        
        # 步骤2: 分章节生成
        print("正在生成章节内容...")
        chapters = {}
        
        # 按章节ID排序
        sorted_chapters = sorted(outline['chapters'].items(), key=lambda x: int(x[0]))
        
        for chapter_id, chapter_info in sorted_chapters:
            title = chapter_info['title']
            content = chapter_info['content']
            
            print(f"生成章节: {title}...")
            # 生成章节内容
            chapter_content = self.generate_chapter(title, content, outline, len_coef, output_dir)
            chapters[chapter_id] = chapter_content
        
        # 步骤3: 组装故事
        print("正在组装故事...")
        final_story = self.assemble_story(outline, chapters)
        
        # 保存最终故事
        with open(os.path.join(output_dir, "final_story.md"), "w", encoding="utf-8") as f:
            f.write(final_story)
        
        print(f"故事生成完成！输出文件保存在: {output_dir}")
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
    
    generator.generate_story(user_prompt, len_coef)
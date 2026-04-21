"""
文档分割模块

支持多种文档格式的加载和分割策略：
- PDF, Markdown, DOCX, HTML, TXT
- 固定长度分割
- 语义分割（基于句子边界）
- 滑动窗口分割
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredMarkdownLoader,
    Docx2txtLoader,
    UnstructuredHTMLLoader,
    TextLoader,
)
from langchain.schema import Document


@dataclass
class ChunkMetadata:
    """文档块元数据"""
    source: str
    chunk_id: int
    page_num: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    token_count: Optional[int] = None


class DocumentLoader:
    """统一文档加载器"""

    SUPPORTED_FORMATS = {
        '.pdf': PyPDFLoader,
        '.md': UnstructuredMarkdownLoader,
        '.markdown': UnstructuredMarkdownLoader,
        '.docx': Docx2txtLoader,
        '.html': UnstructuredHTMLLoader,
        '.htm': UnstructuredHTMLLoader,
        '.txt': TextLoader,
    }

    @classmethod
    def load(cls, file_path: str) -> List[Document]:
        """
        根据文件扩展名自动选择加载器

        Args:
            file_path: 文件路径

        Returns:
            Document 对象列表
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = path.suffix.lower()

        if ext not in cls.SUPPORTED_FORMATS:
            raise ValueError(
                f"不支持的文件格式: {ext}. "
                f"支持的格式: {list(cls.SUPPORTED_FORMATS.keys())}"
            )

        loader_class = cls.SUPPORTED_FORMATS[ext]
        loader = loader_class(str(path))

        try:
            documents = loader.load()
            # 为每个文档添加源文件信息
            for doc in documents:
                doc.metadata['source'] = str(path)
            return documents

        except Exception as e:
            raise RuntimeError(f"加载文件失败 {file_path}: {e}")

    @classmethod
    def load_directory(
        cls,
        directory: str,
        pattern: str = "**/*.*",
        recursive: bool = True
    ) -> List[Document]:
        """
        批量加载目录下的文档

        Args:
            directory: 目录路径
            pattern: 文件匹配模式
            recursive: 是否递归搜索子目录

        Returns:
            所有文档的合并列表
        """
        dir_path = Path(directory)

        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")

        all_documents = []
        files = list(dir_path.glob(pattern)) if recursive else list(dir_path.glob(pattern))

        for file_path in files:
            if file_path.is_file() and file_path.suffix.lower() in cls.SUPPORTED_FORMATS:
                try:
                    docs = cls.load(str(file_path))
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"警告: 跳过文件 {file_path}, 错误: {e}")

        return all_documents


class DocumentSplitter:
    """文档分割器 - 支持多种分割策略"""

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        length_function: callable = len,
    ):
        """
        初始化分割器

        Args:
            strategy: 分割策略 ("recursive", "sentence", "token")
            chunk_size: 块大小（字符数或token数）
            chunk_overlap: 块之间重叠大小
            separators: 自定义分隔符（仅用于recursive策略）
            length_function: 计算长度的函数
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", " ", ""]
        self.length_function = length_function

        # 根据策略创建对应的分割器
        if strategy == "recursive":
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=self.separators,
                length_function=length_function,
            )
        elif strategy == "token":
            self.splitter = SentenceTransformersTokenTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            raise ValueError(f"不支持的分割策略: {strategy}")

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        分割文档列表

        Args:
            documents: 原始文档列表

        Returns:
            分割后的文档块列表
        """
        chunks = self.splitter.split_documents(documents)

        # 为每个块添加额外的元数据
        for idx, chunk in enumerate(chunks):
            chunk.metadata['chunk_id'] = idx
            chunk.metadata['chunk_size'] = self.length_function(chunk.page_content)

        return chunks

    def split_text(self, text: str) -> List[str]:
        """
        分割纯文本

        Args:
            text: 输入文本

        Returns:
            分割后的文本块列表
        """
        return self.splitter.split_text(text)


class SlidingWindowSplitter:
    """滑动窗口分割器 - 保持上下文连续性"""

    def __init__(
        self,
        window_size: int = 512,
        stride: int = 256,
        length_function: callable = len,
    ):
        """
        Args:
            window_size: 窗口大小
            stride: 滑动步长
            length_function: 长度计算函数
        """
        self.window_size = window_size
        self.stride = stride
        self.length_function = length_function

    def split_text(self, text: str) -> List[str]:
        """按滑动窗口分割文本"""
        chunks = []
        start = 0
        text_length = self.length_function(text)

        while start < text_length:
            end = start + self.window_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += self.stride

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """按滑动窗口分割文档"""
        all_chunks = []

        for doc in documents:
            text_chunks = self.split_text(doc.page_content)

            for idx, chunk in enumerate(text_chunks):
                new_doc = Document(
                    page_content=chunk,
                    metadata={
                        **doc.metadata,
                        'chunk_id': idx,
                        'window_start': idx * self.stride,
                        'window_size': self.window_size,
                    }
                )
                all_chunks.append(new_doc)

        return all_chunks


class SemanticSplitter:
    """语义分割器 - 基于句子边界的智能分割

    尝试在语义边界（句子、段落）处进行分割，保持内容的完整性
    """

    # 中英文句子边界模式
    SENTENCE_PATTERN = re.compile(
        r'([。！？\.!?]+)\s+',
    )

    PARAGRAPH_PATTERN = re.compile(
        r'(\n\s*\n)',
    )

    def __init__(
        self,
        max_chunk_size: int = 1000,
        min_chunk_size: int = 100,
    ):
        """
        Args:
            max_chunk_size: 最大块大小
            min_chunk_size: 最小块大小
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size

    def split_text(self, text: str) -> List[str]:
        """基于语义边界分割文本"""
        # 首先按段落分割
        paragraphs = self.PARAGRAPH_PATTERN.split(text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            # 如果当前段落加上后超过限制
            if len(current_chunk) + len(para) > self.max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                # 如果单个段落太长，需要进一步按句子分割
                if len(para) > self.max_chunk_size:
                    sentences = self._split_long_paragraph(para)
                    chunks.extend(sentences[:-1])  # 除了最后一句
                    current_chunk = sentences[-1] if sentences else ""
                else:
                    current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para

        # 添加最后一个块
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _split_long_paragraph(self, text: str) -> List[str]:
        """分割过长的段落"""
        sentences = self.SENTENCE_PATTERN.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        current_chunk = ""

        for sent in sentences:
            if len(current_chunk) + len(sent) > self.max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sent
            else:
                current_chunk += sent

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """基于语义分割文档"""
        all_chunks = []

        for doc in documents:
            text_chunks = self.split_text(doc.page_content)

            for idx, chunk in enumerate(text_chunks):
                new_doc = Document(
                    page_content=chunk,
                    metadata={
                        **doc.metadata,
                        'chunk_id': idx,
                        'split_strategy': 'semantic',
                    }
                )
                all_chunks.append(new_doc)

        return all_chunks


# ==================== 工厂函数 ====================

def create_splitter(
    strategy: str = "recursive",
    **kwargs
) -> DocumentSplitter | SlidingWindowSplitter | SemanticSplitter:
    """
    创建分割器的工厂函数

    Args:
        strategy: 分割策略 ("recursive", "sliding_window", "semantic")
        **kwargs: 分割器参数

    Returns:
        分割器实例
    """
    strategy_map = {
        "recursive": DocumentSplitter,
        "sliding_window": SlidingWindowSplitter,
        "semantic": SemanticSplitter,
    }

    if strategy not in strategy_map:
        raise ValueError(
            f"不支持的分割策略: {strategy}. "
            f"可用策略: {list(strategy_map.keys())}"
        )

    return strategy_map[strategy](**kwargs)


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 示例1: 加载单个PDF文件
    print("=== 示例1: 加载PDF ===")
    try:
        docs = DocumentLoader.load("data/example.pdf")
        print(f"加载了 {len(docs)} 页")
    except FileNotFoundError:
        print("PDF文件不存在，跳过")

    # 示例2: 批量加载目录
    print("\n=== 示例2: 批量加载 ===")
    all_docs = DocumentLoader.load_directory("data")
    print(f"总共加载了 {len(all_docs)} 个文档")

    # 示例3: 使用不同策略分割
    print("\n=== 示例3: 文档分割 ===")

    # 创建测试文本
    test_text = """
    RAG技术是一种结合检索和生成的混合方法。
    它通过从外部知识库检索相关信息来增强大语言模型的能力。
    这样可以有效减少幻觉问题，提高回答的准确性。

    在实际应用中，RAG主要包含三个阶段：
    索引、检索和生成。
    每个阶段都有多种优化策略。
    """

    test_doc = Document(page_content=test_text, metadata={"source": "test"})

    # 策略1: 递归分割
    recursive_splitter = create_splitter(strategy="recursive", chunk_size=100)
    recursive_chunks = recursive_splitter.split_documents([test_doc])
    print(f"\n递归分割: {len(recursive_chunks)} 个块")
    for i, chunk in enumerate(recursive_chunks):
        print(f"  块{i+1}: {len(chunk.page_content)} 字符")

    # 策略2: 语义分割
    semantic_splitter = create_splitter(strategy="semantic", max_chunk_size=200)
    semantic_chunks = semantic_splitter.split_documents([test_doc])
    print(f"\n语义分割: {len(semantic_chunks)} 个块")
    for i, chunk in enumerate(semantic_chunks):
        print(f"  块{i+1}: {len(chunk.page_content)} 字符")

    # 策略3: 滑动窗口
    sliding_splitter = create_splitter(strategy="sliding_window", window_size=80, stride=40)
    sliding_chunks = sliding_splitter.split_documents([test_doc])
    print(f"\n滑动窗口: {len(sliding_chunks)} 个块")
    for i, chunk in enumerate(sliding_chunks):
        print(f"  块{i+1}: {len(chunk.page_content)} 字符")
